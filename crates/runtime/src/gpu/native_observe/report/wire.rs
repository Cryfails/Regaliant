use super::super::{self as obs, Row, Tag, U};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::io::{BufReader, Cursor, Read};
use std::path::Path;

#[cfg(test)]
pub(super) const WINDOWS: [&str; 5] = ["A", "O", "A2", "S", "A3"];
const HISTORY: u64 = 1 << 55;
const MAX_EPOCH: u64 = (1 << 23) - 1;
const V3_DETAIL_ROWS: u64 = 10 * 8 * 1_024;
const V3_HISTORY_ROWS: u64 = 4 * 4_096;
const V3_WRITERS: u64 = 128;
const V3_SOURCE_SLOTS: u64 = 8;
const V3_SUBMISSIONS: u64 = 512;

fn read<const N: usize>(src: &mut impl Read) -> Result<[u8; N], String> {
    let mut bytes = [0; N];
    src.read_exact(&mut bytes).map_err(|err| err.to_string())?;
    Ok(bytes)
}

fn words<const N: usize>(src: &mut impl Read) -> Result<[u64; N], String> {
    let mut result = [0; N];
    for value in &mut result {
        *value = u64::from_le_bytes(read(src)?);
    }
    Ok(result)
}

fn section<const N: usize>(src: &mut Cursor<Vec<u8>>, cap: u64) -> Result<Vec<[u64; N]>, String> {
    let [len] = words(src)?;
    let available = (src.get_ref().len() as u64).saturating_sub(src.position());
    if len > cap || len.checked_mul(N as u64).and_then(|n| n.checked_mul(8)).is_none_or(|n| n > available) {
        return Err("invalid metadata section size".into());
    }
    (0..len).map(|_| words(src)).collect()
}

fn string(src: &mut Cursor<Vec<u8>>) -> Result<String, String> {
    let [len] = words(src)?;
    if len > src.get_ref().len() as u64 - src.position() {
        return Err("invalid metadata string size".into());
    }
    let mut bytes = vec![0; len as usize];
    src.read_exact(&mut bytes).map_err(|err| err.to_string())?;
    String::from_utf8(bytes).map_err(|err| err.to_string())
}

#[derive(Default)]
pub(super) struct Audit {
    pub present: bool,
    pub precise: bool,
    pub writers: Vec<[u64; 8]>,
    pub logical: Vec<[u64; 6]>,
}

#[derive(Clone, Copy)]
pub(super) struct Boundary {
    pub role: u64,
    pub sequence: u64,
    pub queue: u64,
    pub submission: u64,
    pub tick: u64,
    pub ticket: u64,
    pub ordinal: u64,
    pub generation: u64,
    pub presented: u64,
    pub shown: u64,
    pub samples: [u64; 2],
    pub width: u64,
    pub miss: u64,
}

impl Boundary {
    fn parse(row: [u64; 14]) -> Self {
        let [role, sequence, queue, submission, tick, ticket, ordinal, generation, presented, shown, before, after, width, miss] = row;
        Self { role, sequence, queue, submission, tick, ticket, ordinal, generation, presented, shown, samples: [before, after], width, miss }
    }

    pub(super) fn edge(self) -> Option<[u64; 6]> {
        (!(self.presented == U || self.shown == U || self.shown < self.presented)
            && ![self.ordinal, self.generation, self.submission, self.tick].contains(&U)
            && self.generation != 0 && self.presented != 0)
            .then_some([self.ordinal, self.generation, self.submission, self.tick, self.presented, self.shown])
    }
}

#[derive(Default)]
pub(super) struct Metadata {
    pub version: u32,
    pub frequency: u64,
    pub boot: (u64, u64),
    pub epoch: u64,
    pub level: u64,
    pub requested: u64,
    pub intervals: u64,
    pub reset: u64,
    pub report: u64,
    pub stop: u64,
    pub numbers: [u64; 3],
    pub ticks: [u64; 3],
    pub flags: u64,
    pub memory: [u64; 4],
    pub gap_us: u64,
    pub trim: u64,
    pub label: String,
    pub revision: String,
    pub revision_kind: u64,
    pub build: String,
    pub drops: [u64; 12],
    pub queues: BTreeMap<u64, u64>,
    pub writers: Vec<[u64; 5]>,
    pub levels: Vec<[u64; 4]>,
    pub sites: Vec<[u64; 6]>,
    pub status: [[u64; 19]; 2],
    pub reset_sequence: u64,
    pub burst_cycles: u64,
    pub boundaries: Vec<Boundary>,
    pub audit: [Audit; 4],
    pub series: obs::Series,
    pub mask: u64,
    pub producers: u32,
    pub quiet: bool,
    pub allocation: [u64; 5],
    pub source_slots: u64,
    pub callers: Vec<[u64; 12]>,
    pub counter_sections: Option<CounterSections>,
}

pub(super) struct Probe {
    pub kind: obs::probe::Kind,
    pub origin: u64,
    pub cut: u64,
    pub complete: bool,
    pub unassigned: u64,
    pub boundary: u64,
    pub writers: u64,
    pub bins: Vec<[u64; 17]>,
}

impl Probe {
    pub(super) fn scored_hits(&self) -> Option<u128> {
        (self.kind == obs::probe::Kind::Entry && self.complete && self.unassigned == 0 && self.boundary == 0)
            .then(|| self.bins[1..9].iter().flat_map(|row| &row[1..]).map(|&n| u128::from(n)).sum())
            .filter(|&n| n != 0)
    }
}

pub(super) struct CounterSections {
    pub missing: u64,
    pub entry_boot: bool,
    pub probe_bytes: u64,
    pub selection: u64,
    pub probe_state: u64,
    pub probe: Option<Probe>,
    pub cuts: [Option<(u64, bool)>; 2],
    pub payload: obs::CounterPayload,
}

fn optional_rows<const N: usize>(src: &mut Cursor<Vec<u8>>, limit: u64, selected: bool) -> Result<Option<(u64, Vec<[u64; N]>)>, String> {
    match words(src)? {
        [1] if selected => {
            let [lost] = words(src)?;
            Ok(Some((lost, section(src, limit)?)))
        }
        [U] if selected => Ok(None),
        [0] if !selected => Ok(None),
        _ => Err("invalid counter availability".into()),
    }
}

impl CounterSections {
    fn valid_selection(&self, series: obs::Series, label: &str, mask: u64, reset: u64) -> bool {
        use obs::probe::Kind;
        let before_reset = || self.probe.as_ref().is_none_or(|p| p.origin <= reset && (p.cut == U || p.cut / 2 <= reset));
        match Kind::decode(self.selection) {
            None => self.selection == 0 && !matches!(label, "E" | "K")
                && !(self.entry_boot && obs::scheduled_preflight(series, label).is_some()),
            Some(Kind::Packets) if series == obs::Series::PacketDiagnostic => label == "K"
                && mask == u64::from(obs::group::PACKET_PROBE) && self.probe_bytes != 0
                && self.probe.as_ref().is_none_or(|p| p.origin == reset),
            Some(selected) if self.entry_boot => match selected {
                Kind::Entry => label == "E" && mask == u64::from(obs::group::ENTRY_PROBE)
                    && self.probe.as_ref().is_none_or(|p| p.origin == reset),
                Kind::Hits => series == obs::Series::Normal && label == "O" && mask == 0 && before_reset(),
                Kind::Packets => matches!(series, obs::Series::Normal | obs::Series::EntryCoverage)
                    && label == "S" && mask == 0 && before_reset(),
            },
            Some(_) => false,
        }
    }

    fn read(
        src: &mut Cursor<Vec<u8>>, source_slots: u64, status: &[[u64; 19]; 2], audit: &[Audit; 4], effective: u32, level: u64,
    ) -> Result<Self, String> {
        let [missing, boot, probe_bytes, selection, state] = words(src)?;
        if missing & !0x1f != 0 || boot > 1 || (boot == 1 && probe_bytes == 0)
            || (selection == 0 && state != 0) || (selection != 0 && !matches!(state, 1 | U))
        {
            return Err("invalid version four section manifest".into());
        }
        let probe = if state == 1 {
            let [kind, origin, cut, complete, unassigned, boundary, writers] = words(src)?;
            let kind = obs::probe::Kind::decode(kind).filter(|k| *k as u64 == selection).ok_or("invalid probe kind")?;
            let bins = section::<17>(src, 10)?;
            let guard = origin.checked_add(10).ok_or("probe origin overflow")?;
            let possible_complete = cut != U && guard <= cut / 2;
            if bins.len() != 10 || complete > 1 || (complete == 1 && !possible_complete)
                || writers > V3_WRITERS || (cut != U && cut / 2 < origin)
                || !bins.iter().enumerate().all(|(bin, row)| row[0] == bin as u64 && row[kind.columns() + 1..].iter().all(|&n| n == 0))
            {
                return Err("invalid probe bins".into());
            }
            let attempts = |row: &[u64; 17]| row[1..10].chunks_exact(3).map(|c| u128::from(c[0])).sum::<u128>();
            let entries = if kind == obs::probe::Kind::Packets {
                if !bins.iter().all(|row| row[1..10].chunks_exact(3).all(|c| {
                    c[1].checked_add(c[2]).is_some_and(|n| n <= c[0] && (complete == 0 || n == c[0]))
                })) {
                    return Err("invalid packet probe conservation".into());
                }
                bins.iter().map(attempts).sum::<u128>()
            } else {
                bins.iter().flat_map(|r| &r[1..]).map(|&n| u128::from(n)).sum::<u128>()
            };
            if u128::from(boundary) > entries || (writers == 0) != (entries == 0) {
                return Err("invalid probe writer or boundary total".into());
            }
            Some(Probe { kind, origin, cut, complete: complete == 1, unassigned, boundary, writers, bins })
        } else {
            None
        };
        let mut cuts = [None; 2];
        for (slot, cut) in cuts.iter_mut().enumerate() {
            let [present] = words(src)?;
            let legacy = &audit[slot * 2..slot * 2 + 2];
            if present > 1 || legacy.iter().any(|a| a.present != (present == 1)) {
                return Err("invalid counter cut presence".into());
            }
            if present == 0 {
                continue;
            }
            let [epoch, draw, dispatch, precise] = words(src)?;
            if epoch > MAX_EPOCH || epoch == 0 || precise > 1 || status[slot][..3] != [1, draw, dispatch] {
                return Err("invalid coherent status cut".into());
            }
            for old in legacy {
                let versions = section::<6>(src, V3_WRITERS)?;
                let after = section::<8>(src, V3_WRITERS * (source_slots + 1))?;
                let logical = section::<6>(src, V3_WRITERS)?;
                if versions.len() != V3_WRITERS as usize || old.precise != (precise == 1)
                    || (precise == 1 && (after != old.writers || logical != old.logical
                        || versions.iter().any(|v| v[..3] != v[3..] || v.iter().any(|&n| n & 1 != 0))))
                {
                    return Err("invalid versioned executor endpoints".into());
                }
            }
            *cut = Some((epoch, precise == 1));
        }
        let lower = effective & obs::group::LOWER != 0;
        let payload = obs::CounterPayload {
            spans: optional_rows(src, 32_768, effective & obs::group::UPPER != 0)?,
            capacity: optional_rows(src, 65_536, lower)?,
            queues: optional_rows(src, 65_536, lower)?,
            population: optional_rows(src, (obs::population::SLOTS * obs::WRITERS) as u64, lower)?,
            repeats: optional_rows(src, 65_536, lower && level == 2)?,
            watches: optional_rows(src, 85, effective & (obs::group::RESOURCES | obs::group::HISTORY) != 0)?,
        };
        if missing != payload.missing(effective, level) {
            return Err("counter availability disagrees with section manifest".into());
        }
        if let Some((loss, rows)) = &payload.capacity {
            let keys = rows.iter().map(|r| (r[0], r[1], if r[0] == 2 { r[2] } else { 0 })).collect::<BTreeSet<_>>();
            let lost = rows.iter().filter(|r| r[0] == 1).try_fold(0u64, |sum, r| sum.checked_add(r[2]));
            if keys.len() != rows.len() || ![(0, 0, 0), (0, 1, 0)].into_iter().all(|k| keys.contains(&k))
                || rows.iter().filter(|r| r[0] == 3).count() != 1 || lost != Some(*loss)
                || rows.iter().any(|r| match r[0] {
                    0 => r[1] > 1 || r[3] == 0 || r[3] > r[4] || r[6] != 4096 || r[7] != 0,
                    1 => r[1] > 8 || r[3..] != [0; 5],
                    2 => r[1] == U || r[2] > 1 || r[4..] != [0; 4],
                    3 => r[1..7].contains(&0) || r[7] != 0,
                    _ => true,
                })
            {
                return Err("invalid submission capacity manifest".into());
            }
        }
        if let Some((_, rows)) = &payload.queues {
            let keys = rows.iter().map(|r| (r[0], r[1], if matches!(r[0], 2 | 3) { r[2] } else { 0 })).collect::<BTreeSet<_>>();
            if keys.len() != rows.len() || rows.iter().any(|r| {
                r[1] == U || r[0] > 4 || (matches!(r[0], 2 | 3) && r[2] >= 12)
            }) || rows.iter().filter(|r| r[0] == 0).any(|r| {
                !keys.contains(&(1, r[1], 0)) || (0..12).any(|role| {
                    !keys.contains(&(2, r[1], role)) || !keys.contains(&(3, r[1], role))
                })
            }) {
                return Err("invalid queue cohort counters".into());
            }
        }
        if let Some((_, rows)) = &payload.spans {
            if rows.iter().any(|r| {
                let (kind, family, reason) = (r[0] & 0xff, (r[0] >> 8) & 0xff, r[0] >> 16);
                !(1..=6).contains(&kind) || family > 4 || reason > 9
                    || (matches!(kind, 1 | 2 | 3 | 5) && r[8] > r[9])
                    || (matches!(kind, 1 | 3 | 5) && (r[8] & 3 != 0 || r[9] & 3 != 0))
                    || (matches!(kind, 4 | 6) && (r[3] == 0 || family == 0))
            }) {
                return Err("invalid coarse span, list or translation counters".into());
            }
        }
        if let Some((loss, rows)) = &payload.watches {
            if rows.len() != 85 || rows[84][0] != 2 || rows[84][10..] != [0; 2]
                || rows[..84].iter().enumerate().any(|(i, row)| {
                    let id = if i < 80 { [0, (i / 8) as u64, (i % 8) as u64, 1024] }
                        else { [1, 0, (i - 80) as u64, 4096] };
                    row[..4] != id || row[6] > 1 || row[7] > row[6] || row[10] > row[11] || row[11] > row[3]
                        || (row[7] == 1) != (row[10] != 0)
                })
                || rows[..84].iter().try_fold(rows[84][9], |sum, r| sum.checked_add(r[9])) != Some(*loss)
            {
                return Err("invalid watch quota or loss counters".into());
            }
        }
        if let Some((_, rows)) = &payload.population {
            if rows.windows(2).any(|pair| pair[0][..5] >= pair[1][..5]) || rows.iter().any(|row| {
                use obs::population as p;
                let members = row[5 + p::MEMBERS];
                (row[1] != U && row[1] > u64::from(u32::MAX)) || row[2] > 4 || row[3] > p::IB_EXTENT_UNVERIFIED
                    || (row[4] > obs::code::kind::SIDE_EFFECT && row[4] != U)
                    || [p::UNKNOWN_CARDINALITY, p::SUBSTITUTIONS, p::GROUPED].into_iter().any(|i| row[5 + i] > members)
                    || row[5 + p::DISPOSITIONS..].chunks_exact(5).any(|c| c[0] > members || c[2] > c[1] || c[4] > c[3])
            }) {
                return Err("invalid keyed population counters".into());
            }
        }
        Ok(Self { missing, entry_boot: boot == 1, probe_bytes, selection, probe_state: state, probe, cuts, payload })
    }
}

pub(super) fn valid_build_id(id: &str) -> bool {
    // build_id writes the 16-byte RSDS GUID followed by its u32 age in hex.
    (33..=40).contains(&id.len()) && id.bytes().all(|b| b.is_ascii_hexdigit())
}

impl Metadata {
    pub(super) fn parse(version: u32, bytes: Vec<u8>, faults: &mut BTreeSet<&'static str>) -> Result<Self, String> {
        let mut src = Cursor::new(bytes);
        let [
            frequency,
            boot_tick,
            pid,
            boot_level,
            epoch,
            level,
            requested,
            intervals,
            reset,
            report,
            stop,
            first,
            last,
            trailing,
            first_tick,
            last_tick,
            trailing_tick,
            flags,
            detail_budget,
            history_budget,
            ref_budget,
            peak,
            sample_us,
            gap_us,
            trim,
            _,
            revision_kind,
        ] = words(&mut src)?;
        let label = string(&mut src)?;
        let revision = string(&mut src)?;
        let build = string(&mut src)?;
        let drops = words(&mut src)?;
        let queue_rows = section::<2>(&mut src, 65_536)?;
        let queues: BTreeMap<_, _> = queue_rows.iter().map(|&[q, flags]| (q, flags)).collect();
        let writers = section(&mut src, 128)?;
        let levels = section::<4>(&mut src, 1_024)?;
        let sites = section::<6>(&mut src, 65_536)?;
        let status = [words(&mut src)?, words(&mut src)?];
        let bounded = obs::has_bounded_layout(version);
        let accepted_edges = obs::has_accepted_edges(version);
        let (reset_sequence, burst_cycles, boundaries, audit) = if accepted_edges {
            let [base, cycles] = words(&mut src)?;
            let boundaries = section::<14>(&mut src, 10)?.into_iter().map(Boundary::parse).collect();
            let mut audit: [Audit; 4] = std::array::from_fn(|_| Audit::default());
            for a in &mut audit {
                let [present, precise] = words(&mut src)?;
                let capacity = match version {
                    3 => V3_WRITERS * (V3_SOURCE_SLOTS + 1),
                    4 => V3_WRITERS * (obs::execution::SOURCE_SLOTS as u64 + 1),
                    _ => 128,
                };
                a.writers = section(&mut src, capacity)?;
                a.logical = section(&mut src, 128)?;
                if present > 1 || precise > present || present == 0 && (!a.writers.is_empty() || !a.logical.is_empty()) {
                    faults.insert("counter_manifest");
                }
                a.present = present == 1;
                a.precise = precise == 1;
            }
            (base, cycles, boundaries, audit)
        } else {
            faults.insert("legacy_diagnostic_only");
            (U, 0, Vec::new(), std::array::from_fn(|_| Audit::default()))
        };
        let (series, mask, producers, quiet, allocation, source_slots, callers) = if bounded {
            let [series, mask, producers, quiet, counters, slots, desc_bytes, lost, overhead] = words(&mut src)?;
            let [writers, source_slots] = words(&mut src)?;
            let series = obs::Series::decode(series).ok_or("invalid capture series")?;
            let (valid, expected, detail, history, descriptors, sources) = if version == 3 {
                (mask & !0xff == 0 && !matches!(series, obs::Series::EntryCoverage | obs::Series::PacketDiagnostic),
                    obs::v3_producer_selection(level, mask), V3_DETAIL_ROWS * 96, V3_HISTORY_ROWS * 96,
                    V3_SUBMISSIONS, V3_SOURCE_SLOTS)
            } else {
                (obs::group::valid(mask), obs::group::effective(level, mask),
                    (obs::DETAIL_ROWS * obs::ROW_BYTES) as u64, (obs::HISTORY_ROWS * obs::ROW_BYTES) as u64,
                    obs::lower::DESCRIPTOR_CAPACITY as u64, obs::execution::SOURCE_SLOTS as u64)
            };
            if !valid || producers != u64::from(expected) || quiet > 1
                || detail_budget != detail
                || history_budget != history
                || ref_budget != 4 * 1024 * 1024
                || counters.checked_add(desc_bytes).is_none_or(|bytes| bytes > 16 * 1024 * 1024)
                || (if version == 3 { slots != descriptors } else { slots == 0 || slots > descriptors })
                || writers != V3_WRITERS || source_slots != sources
            {
                return Err("invalid bounded capture manifest".into());
            }
            let callers = (0..writers).map(|_| words(&mut src)).collect::<Result<Vec<[u64; 12]>, _>>()?;
            (series, mask, producers as u32, quiet == 1, [counters, slots, desc_bytes, lost, overhead], source_slots, callers)
        } else {
            (obs::Series::Normal, 0, obs::v3_producer_selection(level, 0), false, [0; 5], 0, Vec::new())
        };
        let counter_sections = if version == 4 {
            let sections = CounterSections::read(&mut src, source_slots, &status, &audit, producers, level)?;
            if sections.probe_bytes > allocation[0]
                || (series == obs::Series::EntryCoverage && !sections.entry_boot)
                || (!sections.entry_boot && sections.probe_bytes != 0 && series != obs::Series::PacketDiagnostic)
                || !sections.valid_selection(series, &label, mask, reset_sequence)
                || (sections.payload.losses() != 0 && flags & obs::incomplete::DROPS == 0)
                || (level != 0 && mask == 0 && ((flags & obs::incomplete::COUNTER_SECTIONS != 0) != (sections.missing != 0)))
            {
                return Err("invalid version four selection or budget".into());
            }
            if let Some((_, rows)) = &sections.payload.capacity {
                let slots = rows.iter().find(|r| r[0] == 0 && r[1] == 0).map(|r| r[3]);
                let bytes = rows.iter().find(|r| r[0] == 3).map(|r| r[6]);
                if slots != Some(allocation[1]) || bytes != Some(allocation[2]) {
                    return Err("submission storage disagrees with its budget".into());
                }
            }
            if let Some((_, rows)) = &sections.payload.queues {
                if obs::queue_cuts(rows) & !flags != 0 {
                    return Err("queue or terminal deficit missing from manifest".into());
                }
            }
            if level != 0 && mask == 0 && flags & obs::incomplete::WATCH == 0
                && !sections.payload.watches.as_ref().is_some_and(|(_, rows)| obs::watch::required_slots_retained(rows))
            {
                return Err("required watched examples missing from capture".into());
            }
            if level != 0 && mask == 0 && sections.missing != 0 {
                faults.insert("v4_required_sections_unknown");
            }
            Some(sections)
        } else {
            None
        };
        if src.position() != src.get_ref().len() as u64 {
            return Err("trailing metadata bytes".into());
        }
        if frequency == 0 || sample_us == 0 || gap_us < sample_us || boot_tick == 0 || pid == 0 {
            faults.insert("clock_or_boot");
        }
        let condition = if bounded {
            epoch.checked_sub(1).and_then(|i| series.entries().get(i as usize))
        } else {
            series.entries().iter().find(|c| c.label == label)
        };
        if boot_level != 1 || epoch == 0 || epoch > MAX_EPOCH
            || condition.is_none_or(|c| label != c.label || level != c.level || mask != c.mask || quiet != c.quiet)
        {
            faults.insert("window_level_or_epoch");
        }
        // The offline reader runs from the frozen executable. Match its
        // build-time checkout stamp and RSDS before trusting a measurement.
        // The report also compares RSDS independently with the boot log.
        let valid_stamp = if accepted_edges {
            revision_kind == 1
                && obs::full_revision(&revision)
                && option_env!("DS_NATIVE_OBSERVE_REVISION").is_some_and(|head| head.eq_ignore_ascii_case(&revision))
                && build == crate::build_id()
                && valid_build_id(&build)
        } else {
            matches!(revision_kind, 1 | 2)
                && (7..=64).contains(&revision.len())
                && revision.bytes().all(|b| b.is_ascii_hexdigit())
                && !build.is_empty()
        };
        if !valid_stamp {
            faults.insert("revision");
        }
        if queue_rows.len() != queues.len() || queues.iter().any(|(&q, &f)| q == U || f == 0 || f & !63 != 0) {
            faults.insert("queue_manifest");
        }
        let mut history_epoch = 0u64;
        let mut last_after = 0;
        let mut active = false;
        for &[before, after, value, history] in &levels {
            let expected = match (active, value) {
                (_, 0) => Some(0),
                (false, _) => history_epoch.checked_add(1),
                (true, _) => Some(history_epoch),
            };
            if before < last_after
                || before < boot_tick
                || after < before
                || value > 2
                || expected != Some(history)
                || history > MAX_EPOCH
                || (before <= stop && after >= reset && reset != 0)
            {
                faults.insert("level_history");
            }
            last_after = after;
            active = value != 0;
            if active {
                history_epoch = history;
            }
        }
        if levels.first().map(|x| (x[0], x[2])) != Some((boot_tick, boot_level))
            || levels.iter().rev().find(|x| x[1] <= reset).map(|x| x[2]) != Some(level)
        {
            faults.insert("level_history");
        }
        if writers.len() != 128 || writers.iter().enumerate().any(|(i, w)| w[0] != i as u64) {
            faults.insert("writer_manifest");
        }
        let mut rvas = BTreeSet::new();
        if sites.iter().any(|s| s[0] == U || !rvas.insert(s[0]) || s[1] == 0 || s[4] > 1 || s[5] > 1) {
            faults.insert("site_manifest");
        }
        Ok(Self {
            version,
            frequency,
            boot: (pid, boot_tick),
            epoch,
            level,
            requested,
            intervals,
            reset,
            report,
            stop,
            numbers: [first, last, trailing],
            ticks: [first_tick, last_tick, trailing_tick],
            flags,
            memory: [detail_budget, history_budget, ref_budget, peak],
            gap_us,
            trim,
            label,
            revision,
            revision_kind,
            build,
            drops,
            queues,
            writers,
            levels,
            sites,
            status,
            reset_sequence,
            burst_cycles,
            boundaries,
            audit,
            series, mask, producers, quiet, allocation, source_slots, callers, counter_sections,
        })
    }

    pub fn drops(&self) -> u128 {
        self.drops.iter().copied().map(u128::from).sum::<u128>() + u128::from(self.allocation[3])
    }

    pub fn fingerprints(&self) -> bool {
        if self.sites.is_empty() || self.sites.iter().any(|s| s[2] != s[3] || s[4] != 1) {
            return false;
        }
        if self.version != 4 {
            return true;
        }
        let probe_boot = self.counter_sections.as_ref().is_some_and(|s| s.entry_boot);
        let first = if probe_boot { 0 } else { 8 };
        obs::probe::SITES[first..].iter().all(|&(rva, len, hash)| {
            self.sites.iter().any(|s| s[..3] == [rva, len as u64, hash])
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Flip {
    pub n: u64,
    pub begin: u64,
    pub end: u64,
    pub ticket: u64,
}

pub(super) struct Capture {
    pub meta: Metadata,
    pub rows: Vec<Row>,
    pub faults: BTreeSet<&'static str>,
    pub flips: Vec<Flip>,
    pub reference: Vec<[u64; 8]>,
    pub file_bytes: u64,
    pub history_bytes: u64,
    pub index: HashMap<u64, usize>,
    children: HashMap<u64, Vec<usize>>,
}

fn writer_seq(row: &Row) -> u64 {
    (row.id & 0xff00_0000_0000_0000) | (row.id & 0xffff_ffff)
}

impl Capture {
    pub fn load(path: &Path) -> Result<Self, String> {
        let mut file = BufReader::with_capacity(256 * 1024, File::open(path).map_err(|e| e.to_string())?);
        let h = obs::read_header(&mut file)?;
        let (detail_cap, history_cap) = match h.version {
            3 => (V3_DETAIL_ROWS, V3_HISTORY_ROWS),
            4 => (obs::DETAIL_ROWS as u64, obs::HISTORY_ROWS as u64),
            _ => (4_096 * 1_024, (32 << 20) / 96),
        };
        let metadata_limit = if h.version == 4 { 16 } else { 2 } * 1024 * 1024;
        if h.metadata_bytes > metadata_limit
            || h.detail_rows > detail_cap
            || h.history_rows > history_cap
            || h.reference_samples > 65_536
        {
            return Err("native observe section exceeds capture capacity".into());
        }
        let mut bytes = vec![0; h.metadata_bytes as usize];
        file.read_exact(&mut bytes).map_err(|e| e.to_string())?;
        let mut faults = BTreeSet::new();
        let meta = Metadata::parse(h.version, bytes, &mut faults)?;
        if obs::has_bounded_layout(h.version) && faults.contains("window_level_or_epoch") {
            return Err("invalid bounded window label, level, mask or epoch".into());
        }
        let row_count = h.detail_rows + h.history_rows;
        let mut rows = Vec::with_capacity(row_count as usize);
        let mut index = HashMap::with_capacity(row_count as usize);
        let mut children: HashMap<_, Vec<_>> = HashMap::new();
        let mut counts = [[[0u64; 2]; 128]; 2];
        let mut seq = [[0; 128]; 2];
        let mut detail_sequence = [(u64::MAX, 0); 128];
        let mut physical = [None; 2];
        for i in 0..row_count {
            let row = Row::decode(&read(&mut file)?);
            let bank = usize::from(i >= h.detail_rows);
            let w = row.writer as usize;
            let sequence = row.id & 0xffff_ffff;
            let epoch = u64::from(row.epoch);
            let valid_epoch = if bank == 0 {
                epoch == meta.epoch && row.tick >= meta.reset
            } else {
                meta.levels.iter().any(|l| l[2] != 0 && l[3] == epoch && l[0] <= row.tick)
                    && row.tick >= meta.boot.1
                    && row.tick <= meta.stop
            };
            if w >= 128
                || row.id >> 56 != w as u64 + 1
                || ((row.id & HISTORY) != 0) != (bank == 1)
                || epoch == 0
                || ((row.id >> 32) & MAX_EPOCH) != epoch
                || !valid_epoch
                || sequence == 0
                || row.tick == 0
            {
                faults.insert("row_id_epoch_or_writer");
            }
            if w < 128 {
                let count = &mut counts[bank][w];
                count[0] += 1;
                if physical[bank] != Some(w) {
                    count[1] += 1;
                    physical[bank] = Some(w);
                }
                if sequence <= seq[bank][w] {
                    faults.insert("writer_sequence");
                }
                seq[bank][w] = sequence;
                if bank == 0 && row.tick <= meta.stop {
                    detail_sequence[w].0 = detail_sequence[w].0.min(sequence);
                    detail_sequence[w].1 = detail_sequence[w].1.max(sequence);
                }
            }
            if index.insert(writer_seq(&row), i as usize).is_some() {
                faults.insert("duplicate_writer_sequence");
            }
            if row.parent != 0 {
                children.entry(row.parent).or_default().push(i as usize);
            }
            if !(Tag::Flip as u16..=Tag::Signature as u16).contains(&row.tag) {
                faults.insert("unknown_tag");
            }
            rows.push(row);
        }
        if meta.writers.iter().enumerate().any(|(i, w)| {
            counts[0][i][0] != w[1]
                || counts[1][i][0] != w[3]
                || !valid_pages(w[1], w[2], counts[0][i][1])
                || !valid_pages(w[3], w[4], counts[1][i][1])
        }) {
            faults.insert("writer_row_or_page_count");
        }
        if let Some((_, watches)) = meta.counter_sections.as_ref().and_then(|s| s.payload.watches.as_ref()) {
            let detail = watches[..80].iter().map(|r| r[10]).sum::<u64>();
            let history = watches[80..84].iter().map(|r| r[10]).sum::<u64>();
            if detail != h.detail_rows || history != h.history_rows {
                faults.insert("watch_row_balance");
            }
        }
        if meta.level == 0 && row_count != 0 {
            faults.insert("rows_while_off");
        }
        let mut sequence_population = [0; 128];
        for row in &rows {
            let w = row.writer as usize;
            if let Some(&(first, last)) = detail_sequence.get(w) {
                let sequence = row.id & 0xffff_ffff;
                if (first..=last).contains(&sequence) {
                    sequence_population[w] += 1;
                }
            }
        }
        if detail_sequence.iter().zip(sequence_population).any(|(&(first, last), n)| first <= last && last - first + 1 != n) {
            faults.insert("missing_writer_sequence");
        }
        let reference = (0..h.reference_samples).map(|_| words(&mut file)).collect::<Result<Vec<_>, _>>()?;
        let file_bytes = obs::PREFIX_BYTES
            + h.metadata_bytes
            + row_count * obs::ROW_BYTES as u64
            + h.reference_samples * obs::SAMPLE_BYTES
            + obs::FOOTER_BYTES;
        let mut cap = Self {
            meta,
            rows,
            faults,
            reference,
            file_bytes,
            index,
            children,
            flips: Vec::new(),
            history_bytes: h.history_rows * obs::ROW_BYTES as u64,
        };
        cap.validate();
        Ok(cap)
    }

    pub fn get(&self, id: u64) -> Option<&Row> {
        let key = id & 0xff00_0000_ffff_ffff;
        self.index.get(&key).map(|&i| &self.rows[i]).filter(|r| r.id == id)
    }

    pub fn children(&self, id: u64, tag: Tag) -> impl Iterator<Item = &Row> + '_ {
        self.children.get(&id).into_iter().flatten().map(move |&i| &self.rows[i]).filter(move |r| r.tag == tag as u16)
    }

    pub fn ancestor(&self, row: &Row, tag: Tag) -> Option<&Row> {
        let id = row.parent;
        let mut node = self.get(id);
        for _ in 0..64 {
            let r = node?;
            if r.tag == tag as u16 {
                return Some(r);
            }
            node = self.get(r.parent);
        }
        None
    }

    pub fn before(&self, earlier: &Row, later: &Row) -> bool {
        if earlier.tick > later.tick || earlier.id == later.id {
            return false;
        }
        if earlier.writer == later.writer {
            return (earlier.id as u32) < later.id as u32;
        }
        let mut id = later.parent;
        for _ in 0..64 {
            let Some(row) = self.get(id) else { return false };
            if earlier.writer == row.writer && earlier.id as u32 <= row.id as u32 {
                return true;
            }
            id = row.parent;
        }
        false
    }

    pub fn definition(&self, id: u64, kind: u64) -> Option<Vec<u64>> {
        let head = self.get(id)?;
        if head.tag != Tag::Words as u16 || head.w[1] != 0 {
            return None;
        }
        let mut parts = self.children(id, Tag::Words).collect::<Vec<_>>();
        parts.push(head);
        parts.sort_unstable_by_key(|r| r.w[1]);
        let mut result = Vec::new();
        for part in parts {
            let [subtype, start, count, ..] = part.w;
            if subtype != kind
                || start != result.len() as u64
                || count > 5
                || (count == 0 && part.id != id)
                || part.writer != head.writer
                || (part.id != id && !self.before(head, part))
            {
                return None;
            }
            result.extend_from_slice(&part.w[3..3 + count as usize]);
        }
        Some(result)
    }

    pub fn flip(&self, tick: u64) -> Option<u64> {
        let i = self.flips.partition_point(|f| f.end <= tick);
        self.flips.get(i).filter(|f| f.begin <= tick).map(|f| f.n)
    }

    pub fn crosses_off(&self, before: u64, after: u64) -> bool {
        self.meta.levels.iter().any(|l| {
            l[2] == 0
                && l[0] <= after
                && self.meta.levels.iter().find(|n| n[0] >= l[1] && n[2] != 0).is_none_or(|n| n[1] >= before)
        })
    }

    fn validate(&mut self) {
        let mut parent_bad = false;
        let mut range_bad = false;
        let mut words_bad = false;
        let mut flags = BTreeMap::<u64, u64>::new();
        let mut flip_rows = Vec::new();
        for row in &self.rows {
            if row.parent != 0
                && self.get(row.parent).is_none_or(|p| {
                    p.tick > row.tick
                        || p.id == row.id
                        || (p.writer == row.writer && p.id as u32 >= row.id as u32)
                        || ((p.id & HISTORY) == 0 && (row.id & HISTORY) != 0)
                })
            {
                parent_bad = true;
            }
            let w = row.w;
            let check_range = match row.tag {
                t if t == Tag::Span as u16 => {
                    if w[7] != U && w[7] & 4 != 0 {
                        w[2] != U || w[3] != U
                    } else {
                        w[2] == U || w[3] == U || w[2] >= w[3]
                    }
                }
                t if t == Tag::Copy as u16 || t == Tag::Patch as u16 => {
                    [w[0], w[2]].into_iter().filter(|&b| b != U).any(|b| w[4] != U && range(b, w[4]).is_none())
                }
                t if t == Tag::Packet as u16 => w[2] != U && w[2].checked_mul(4).and_then(|n| range(w[0], n)).is_none(),
                _ => false,
            };
            range_bad |= check_range;
            if row.tag == Tag::Words as u16 {
                words_bad |= w[2] > 5
                    || w[1].checked_add(w[2]).is_none()
                    || if w[1] == 0 {
                        self.definition(row.id, w[0]).is_none()
                    } else {
                        self.get(row.parent).is_none_or(|p| p.tag != Tag::Words as u16 || p.w[1] != 0)
                    };
            }
            match row.tag {
                t if t == Tag::Submit as u16 => *flags.entry(w[0]).or_default() |= 4,
                t if t == Tag::Root as u16 => *flags.entry(w[0]).or_default() |= 8,
                t if t == Tag::Batch as u16 => *flags.entry(w[2]).or_default() |= 16,
                t if t == Tag::Flip as u16 => flip_rows.push(row),
                _ => {}
            }
        }
        if !parent_bad {
            // Equal QPC readings can hide a cross-writer cycle.
            let mut seen = vec![0u8; self.rows.len()];
            let mut trail = Vec::new();
            for (i, _) in self.rows.iter().enumerate() {
                let mut next = Some(i);
                while let Some(j) = next {
                    match seen[j] {
                        1 => {
                            parent_bad = true;
                            break;
                        }
                        2 => break,
                        _ => {}
                    }
                    seen[j] = 1;
                    trail.push(j);
                    let key = self.rows[j].parent & 0xff00_0000_ffff_ffff;
                    next = self.index.get(&key).copied();
                }
                for j in trail.drain(..) {
                    seen[j] = 2;
                }
            }
        }
        if parent_bad {
            self.faults.insert("parent_reference");
        }
        if range_bad {
            self.faults.insert("span_or_packet_arithmetic");
        }
        if words_bad {
            self.faults.insert("definition_continuity");
        }
        if flags.iter().any(|(q, &f)| self.meta.queues.get(q).is_none_or(|v| v & 28 != f))
            || self.meta.queues.iter().any(|(q, &f)| f & 28 != flags.get(q).copied().unwrap_or(0))
        {
            self.faults.insert("queue_witness");
        }
        let [first, last, trailing] = self.meta.numbers;
        let [start, end, tail] = self.meta.ticks;
        if self.meta.requested != 8
            || self.meta.intervals != 8
            || first.checked_add(8) != Some(last)
            || last.checked_add(1) != Some(trailing)
            || trailing == U
            || !(self.meta.boot.1 <= self.meta.reset
                && self.meta.reset <= start
                && start < end
                && end < tail
                && end <= self.meta.report
                && self.meta.report <= self.meta.stop
                && tail <= self.meta.stop
                && (!obs::has_bounded_layout(self.meta.version) || tail <= self.meta.report))
        {
            self.faults.insert("flip_bounds");
        }
        if obs::has_accepted_edges(self.meta.version) {
            let m = &self.meta;
            let ordered = m.boundaries.len() == 10
                && m.reset_sequence != U
                && m.boundaries.iter().enumerate().all(|(role, b)| {
                    b.role == role as u64
                        && m.reset_sequence.checked_add(1 + b.role) == Some(b.sequence)
                        && b.queue == u64::from(crate::gpu::GFX)
                        && ![b.sequence, b.submission, b.tick, b.ordinal, b.generation].contains(&U)
                        && (m.reset..=m.stop).contains(&b.tick)
                        && if m.quiet { b.miss == 6 && b.samples == [U; 2] && b.width == U && m.burst_cycles == 0 }
                            else { b.miss <= 5 || obs::has_bounded_layout(m.version) && matches!(b.miss, 7..=9) }
                })
                && m.boundaries.windows(2).all(|p| p[0].tick < p[1].tick)
                && [0, 8, 9].into_iter().zip(m.numbers.into_iter().zip(m.ticks)).all(|(i, (n, t))| {
                    (m.boundaries[i].sequence, m.boundaries[i].tick) == (n, t)
                });
            if !ordered {
                self.faults.insert("fixed_boundary_table");
            } else {
                self.flips.extend(m.boundaries[..9].windows(2).map(|pair| Flip {
                    n: pair[1].sequence, begin: pair[0].tick, end: pair[1].tick, ticket: pair[1].ticket,
                }));
            }
            let mut seen = BTreeSet::new();
            let contradictory = flip_rows.iter().any(|r| !seen.insert(r.w[0]) || !m.boundaries.iter().any(|b| {
                (r.tick, r.w[0], r.w[1], r.w[2], r.w[3], r.w[4]) == (b.tick, b.sequence, b.submission, b.ticket, b.ordinal, b.generation)
            }));
            if contradictory {
                self.faults.insert("contradictory_detail_flip");
            }
            if !obs::has_bounded_layout(m.version) && m.level != 0 && (flip_rows.len() != 10 || !ordered || contradictory) {
                self.faults.insert("accepted_flip_sequence");
            }
        } else if self.meta.level != 0 {
            flip_rows.sort_unstable_by_key(|r| (r.tick, r.id));
            if flip_rows.len() != 10
                || flip_rows.first().map(|r| (r.w[0], r.tick)) != Some((first, start))
                || flip_rows.get(8).map(|r| (r.w[0], r.tick)) != Some((last, end))
                || flip_rows.get(9).map(|r| (r.w[0], r.tick)) != Some((trailing, tail))
                || flip_rows.windows(2).any(|p| p[0].w[0].checked_add(1) != Some(p[1].w[0]) || p[0].tick >= p[1].tick)
            {
                self.faults.insert("accepted_flip_sequence");
            } else {
                self.flips.extend(flip_rows[..9].windows(2).map(|p| Flip {
                    n: p[1].w[0],
                    begin: p[0].tick,
                    end: p[1].tick,
                    ticket: p[1].w[2],
                }));
            }
        }
        if self.reference.iter().any(|s| s[0] > s[7] || s[0] < self.meta.boot.1)
            || self.reference.windows(2).any(|p| p[0][7] > p[1][0] || (2..6).any(|i| p[0][i] > p[1][i]))
            || self.meta.status.iter().any(|s| {
                s[0] != 1
                    || s[3] > s[10]
                    || s[10] > s[11]
                    || s[11] > s[18]
                    || !(s[7]..=s[15]).contains(&s[1])
                    || !(s[8]..=s[16]).contains(&s[2])
            })
        {
            self.faults.insert("reference_samples_or_status");
        }
    }
}

fn valid_pages(rows: u64, pages: u64, runs: u64) -> bool {
    pages >= rows.div_ceil(1_024) && pages <= rows && pages >= runs
}

pub(super) fn range(base: u64, bytes: u64) -> Option<std::ops::Range<u64>> {
    if base == U || bytes == U || bytes == 0 {
        return None;
    }
    Some(base..base.checked_add(bytes)?)
}

#[cfg(test)]
pub(super) fn fixture(rows: Vec<Row>) -> Capture {
    let index = rows.iter().enumerate().map(|(i, row)| (writer_seq(row), i)).collect();
    let mut children = HashMap::<_, Vec<_>>::new();
    for (i, r) in rows.iter().enumerate() {
        if r.parent != 0 {
            children.entry(r.parent).or_default().push(i);
        }
    }
    Capture {
        meta: Metadata { level: 2, frequency: 1000, ticks: [100, 900, 1000], ..Metadata::default() },
        rows,
        index,
        children,
        faults: BTreeSet::new(),
        reference: Vec::new(),
        file_bytes: 0,
        history_bytes: 0,
        flips: (1..=8).map(|n| Flip { n, begin: n * 100, end: (n + 1) * 100, ticket: U }).collect(),
    }
}


#[cfg(test)]
mod counter_section_tests {
    use super::*;

    #[test]
    fn a_matching_subset_of_coarse_sites_is_insufficient() {
        let mut meta = Metadata { version: 4, ..Default::default() };
        for &(rva, len, hash) in &obs::probe::SITES[8..] {
            meta.sites.push([rva, len as u64, hash, hash, 1, 0]);
        }
        assert!(meta.fingerprints());
        meta.sites.pop();
        assert!(!meta.fingerprints());
        meta.version = 3;
        assert!(meta.fingerprints());
    }

    #[test]
    fn standalone_packets_are_a_measured_probe_without_entry_boot() {
        let sections = CounterSections {
            missing: 0, entry_boot: false, probe_bytes: 4096,
            selection: obs::probe::Kind::Packets as u64, probe_state: 1,
            probe: Some(Probe {
                kind: obs::probe::Kind::Packets, origin: 20, cut: 60,
                complete: true, unassigned: 0, boundary: 0, writers: 1, bins: vec![[0; 17]; 10],
            }),
            cuts: [None; 2], payload: obs::CounterPayload::default(),
        };
        let mask = u64::from(obs::group::PACKET_PROBE);
        assert!(sections.valid_selection(obs::Series::PacketDiagnostic, "K", mask, 20));
        assert!(!sections.valid_selection(obs::Series::PacketDiagnostic, "K", mask, 21));
        assert!(!sections.valid_selection(obs::Series::Normal, "S", 0, 30));
    }

    #[test]
    fn version_four_round_trips_populated_observation_sections() {
        let mut win = obs::control_tests::closed_window(2);
        win.label = "O";
        win.level = 1;
        win.effective = obs::group::effective(win.level, win.mask);
        win.reset_sequence = Some(20);
        let mut observed = [0; obs::population::WIDTH];
        observed[..5].copy_from_slice(&[21, u64::from(crate::gpu::GFX), 1, 3, obs::code::kind::DRAW]);
        observed[5..8].copy_from_slice(&[2, 1, 1]);
        let class_start = 5 + obs::population::DISPOSITIONS;
        observed[class_start..class_start + 5].copy_from_slice(&[2, 40, 10, 2, 0]);
        let mut watches = (0..84).map(|i| {
            let mut row = [0; 12];
            let id = if i < 80 { [0, (i / 8) as u64, (i % 8) as u64, 1024] }
                else { [1, 0, (i - 80) as u64, 4096] };
            row[..4].copy_from_slice(&id);
            row
        }).collect::<Vec<_>>();
        watches[80][4..].copy_from_slice(&[1, 0, 1, 1, 0, 0, 8, 8]);
        watches.push([2, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0]);
        let queue = u64::from(crate::gpu::GFX);
        let mut cohorts = vec![
            [0, queue, 1, 0, 0, 1, 1, 0], [1, queue, 0, 0, 0, 0, 0, 0],
            [4, queue, 8, 8, 9, 9, 0, 0],
        ];
        for role in 0..12 {
            let n = u64::from(role == 1);
            cohorts.push([2, queue, role, 2 * n, n, 0, 2 * n, 0]);
            cohorts.push([3, queue, role, 0, n, 2 * n, n, 0]);
        }
        let payload = obs::CounterPayload {
            spans: Some((0, vec![[0x030101, 1, 7, 22, 0, 0x5100, 19, 20, 0x8000, 0x8020, 38, 21]])),
            capacity: Some((0, vec![
                [0, 0, 15, 256, 2048, 18, 4096, 0], [0, 1, 20, 128, 16_384, 23, 4096, 0],
                [1, 0, 0, 0, 0, 0, 0, 0], [3, 16_384, 4096, 8192, 64, 8, 2_902_016, 0],
            ])),
            queues: Some((0, cohorts)),
            population: Some((0, vec![observed])),
            repeats: None,
            watches: Some((0, watches)),
        };
        let mut encoded = Vec::new();
        obs::write_counter_sections(&mut encoded, &win, obs::Series::Normal, false, 0, &payload).unwrap();
        let mut bytes = Cursor::new(encoded);
        let audit = std::array::from_fn(|_| Audit::default());
        let sections = CounterSections::read(&mut bytes, V3_SOURCE_SLOTS, &[[0; 19]; 2], &audit, win.effective, win.level).unwrap();
        assert_eq!(bytes.position(), bytes.get_ref().len() as u64);
        assert_eq!(sections.missing, 0);
        assert_eq!(sections.payload.spans, payload.spans);
        assert_eq!(sections.payload.capacity, payload.capacity);
        assert_eq!(sections.payload.queues, payload.queues);
        assert_eq!(sections.payload.population, payload.population);
        assert_eq!(sections.payload.watches, payload.watches);
        let (_, mut cohorts) = sections.payload.queues.unwrap();
        assert_eq!(obs::queue_cuts(&cohorts), 0);
        cohorts.iter_mut().find(|r| r[0] == 3 && r[2] == 1).unwrap()[4] = 0;
        assert_eq!(obs::queue_cuts(&cohorts), obs::incomplete::BATCH);
    }

    #[test]
    fn version_four_extension_round_trips_missing_preflight_and_no_cut() {
        let mut window = obs::control_tests::closed_window(4);
        window.label = "S";
        let mut encoded = Vec::new();
        obs::write_counter_sections(&mut encoded, &window, obs::Series::Normal, true, 4_096,
            &obs::CounterPayload::default()).unwrap();
        let mut bytes = Cursor::new(encoded);
        let audit = std::array::from_fn(|_| Audit::default());
        let sections = CounterSections::read(&mut bytes, V3_SOURCE_SLOTS, &[[0; 19]; 2], &audit, window.effective, window.level).unwrap();
        assert_eq!(bytes.position(), bytes.get_ref().len() as u64);
        assert_eq!(sections.probe_state, U);
        assert!(sections.probe.is_none() && sections.cuts == [None; 2]);
        assert!(sections.valid_selection(obs::Series::Normal, "S", 0, 100));
        assert!(!sections.valid_selection(obs::Series::Normal, "O", 0, 100));
        let omitted = CounterSections { selection: 0, probe_state: 0, ..sections };
        assert!(!omitted.valid_selection(obs::Series::Normal, "S", 0, 100));
        assert!(omitted.valid_selection(obs::Series::EntryCoverage, "O", 0, 100));
    }
}
