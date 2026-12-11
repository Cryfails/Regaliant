//! fixm4mem4: the what-if check records folded at each fence. A run-all frame held every `Check`
//! (about 800 bytes; the pm4nra title had about 205 per command over 5,937 commands) until the
//! frame's report. At the first command end after each CP fence every ended command's checks are
//! written once as their report line (the text after `template=`, the same text the frame-end
//! report wrote) into a spool file and freed. The report reads the spool back in command order
//! and gives each line its occurrence, template, blocker waiters and finding counts there, so the
//! frame's report is the one the held path wrote.
//!
//! What a later reader still needs is kept as a bounded summary, never as `Check` records:
//! - the frame-close fence's table slot fallbacks: per (command, stage, slot) whether a known null
//!   or an unproved selection was seen, and the instances of the placeholder selections a device
//!   readback may still withdraw;
//! - `table_readback::forget`, run at the frame-close fence: a tombstone (command, rule, instance)
//!   that withdraws the placeholder lines folded before it;
//! - `canonical()`'s indirect argument residual: the commands that have an IndirectGroups check;
//! - `report_image_visits`: the (image rule, part) pairs seen.
//! Commands a pending reader may still change in place stay unfolded until it runs: CP completion
//! slots, compute and draw argument snapshots, and table probe jobs (MAX_JOBS per frame).
//!
//! Replay-only diagnostics: WhatIf Off has no `Scope`, and nothing here decides a native command.

use super::{At, Blocker, CategoryCounts, Check, DescribeBlocker, Outcome, Rule, Scope, category, wifdraw, wifrange};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::io::{Read as _, Seek as _, SeekFrom, Write as _};

/// The outcomes `table_readback::forget` withdraws once a device readback answers the selection.
pub(super) fn forgettable(outcome: Outcome) -> bool {
    matches!(outcome,
        Outcome::Unresolved("device_table_address" | "device_table_words" | "null_slot_selection_on_device" | "unproved_slot_selection_on_device")
        | Outcome::NotApplicable("entry_not_null_or_unproved"))
}

const TABLE_SELECTION: Rule = Rule::Range(wifrange::RangeRule::TableSelection);

/// Per (command, stage, slot): what the folded TableSelection part 0 lines gave the slot domain.
#[derive(Default)]
struct SiteSummary {
    known_null: bool,
    unproved: bool,
    /// Placeholder selections (instance, chunk) a later `forget` may withdraw.
    placeholders: Vec<(u64, u32)>,
}

/// Where folded lines live: a spool file, or memory when the file cannot be made (a named frame event).
enum Spool {
    File { out: std::io::BufWriter<std::fs::File>, path: std::path::PathBuf, reader: Option<std::fs::File>, error: Option<String> },
    Memory(Vec<u8>),
}

impl Spool {
    fn new(events: &mut BTreeSet<String>) -> (Self, u64) {
        static SPOOLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = SPOOLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("whatif-checks-{}-{n}.spool", std::process::id()));
        match std::fs::File::create(&path) {
            Ok(file) => (Self::File { out: std::io::BufWriter::with_capacity(1 << 20, file), path, reader: None, error: None }, 0),
            Err(error) => {
                events.insert(format!("check_fold_spool_in_memory cause={error}"));
                (Self::Memory(Vec::new()), 0)
            }
        }
    }

    fn write(&mut self, bytes: &[u8]) {
        match self {
            Self::File { out, error, .. } => {
                if error.is_none() && let Err(e) = out.write_all(bytes) {
                    *error = Some(e.to_string());
                }
            }
            Self::Memory(buf) => buf.extend_from_slice(bytes),
        }
    }

    /// The chunk's bytes, or the named cause it cannot be read.
    fn read(&mut self, offset: u64, len: u32, buf: &mut Vec<u8>) -> Result<(), String> {
        buf.clear();
        match self {
            Self::File { out, path, reader, error } => {
                if let Some(error) = error {
                    return Err(format!("check_spool_write_failed={error}"));
                }
                if reader.is_none() {
                    out.flush().map_err(|e| format!("check_spool_flush_failed={e}"))?;
                    *reader = Some(std::fs::File::open(&*path).map_err(|e| format!("check_spool_open_failed={e}"))?);
                }
                let file = reader.as_mut().expect("opened above");
                buf.resize(len as usize, 0);
                file.seek(SeekFrom::Start(offset)).and_then(|_| file.read_exact(buf))
                    .map_err(|e| format!("check_spool_read_failed={e}"))
            }
            Self::Memory(bytes) => {
                buf.extend_from_slice(&bytes[offset as usize..offset as usize + len as usize]);
                Ok(())
            }
        }
    }
}

impl Drop for Spool {
    fn drop(&mut self) {
        if let Self::File { path, reader, .. } = self {
            reader.take();
            let _ = std::fs::remove_file(&*path);
        }
    }
}

/// The report's check section: what the per-command check lines add to the frame's tables.
#[derive(Default)]
pub(super) struct CheckSection {
    pub(super) used: BTreeSet<Rule>,
    pub(super) templates: BTreeMap<(Outcome, &'static str), usize>,
    pub(super) reverse: BTreeMap<Blocker, Vec<(At, Rule, u8, usize)>>,
    pub(super) reasons: BTreeMap<&'static str, CategoryCounts>,
    pub(super) shader_visits: BTreeSet<(&'static str, &'static str)>,
    pub(super) classified: usize,
    pub(super) unresolved: usize,
}

/// A folded command's chunks (offset, length) in fold order; almost every command has one.
enum Chunks {
    One(u64, u32),
    Many(Vec<(u64, u32)>),
}

impl Chunks {
    fn len(&self) -> usize {
        match self { Self::One(..) => 1, Self::Many(chunks) => chunks.len() }
    }

    fn push(&mut self, chunk: (u64, u32)) {
        match self {
            Self::One(offset, len) => *self = Self::Many(vec![(*offset, *len), chunk]),
            Self::Many(chunks) => chunks.push(chunk),
        }
    }

    fn to_vec(&self) -> Vec<(u64, u32)> {
        match self { Self::One(offset, len) => vec![(*offset, *len)], Self::Many(chunks) => chunks.clone() }
    }

    fn heap_bytes(&self) -> usize {
        match self { Self::One(..) => 0, Self::Many(chunks) => chunks.capacity() * std::mem::size_of::<(u64, u32)>() }
    }
}

const NO_CATEGORY: u8 = 0xff;
const EXECUTABLE: u8 = 1;
const PLACEHOLDER: u8 = 2;
/// The line is a table probe's compute slot domain (TableNullSelected part 2); its resource follows.
const PROBE_SLOT: u8 = 4;

pub(super) struct CheckFold {
    spool: Spool,
    written: u64,
    /// Each folded command's chunks.
    index: BTreeMap<At, Chunks>,
    /// (rule, part, records): the occurrence key; with the rule's report id.
    key_ids: BTreeMap<(Rule, u8, Option<wifdraw::RecordSet>), u32>,
    keys: Vec<(Rule, u8, &'static str)>,
    template_ids: BTreeMap<(Outcome, &'static str), u32>,
    template_keys: Vec<(Outcome, &'static str)>,
    blocker_ids: BTreeMap<Blocker, u32>,
    blockers: Vec<Blocker>,
    image_parts: BTreeSet<(Rule, u8)>,
    indirect_groups: BTreeSet<At>,
    table_sites: BTreeMap<At, BTreeMap<(&'static str, usize), SiteSummary>>,
    tombstones: BTreeMap<At, Vec<(Rule, u64, u32)>>,
    /// Per command: (compute slot, chunks before) withdrawn by a finished table probe.
    slot_tombstones: BTreeMap<At, Vec<(usize, u32)>>,
    folded: usize,
    buf: Vec<u8>,
    tail: String,
    masks: BTreeMap<&'static str, u8>,
    occurrences: BTreeMap<u32, usize>,
}

impl CheckFold {
    fn new(events: &mut BTreeSet<String>) -> Self {
        let (spool, written) = Spool::new(events);
        Self {
            spool, written, index: BTreeMap::new(), key_ids: BTreeMap::new(), keys: Vec::new(),
            template_ids: BTreeMap::new(), template_keys: Vec::new(), blocker_ids: BTreeMap::new(), blockers: Vec::new(),
            image_parts: BTreeSet::new(), indirect_groups: BTreeSet::new(), table_sites: BTreeMap::new(),
            tombstones: BTreeMap::new(), slot_tombstones: BTreeMap::new(), folded: 0, buf: Vec::new(), tail: String::new(),
            masks: BTreeMap::new(), occurrences: BTreeMap::new(),
        }
    }

    #[cfg(test)]
    pub(super) fn folded(&self) -> usize { self.folded }

    pub(super) fn commands(&self) -> impl Iterator<Item = &At> + '_ { self.index.keys() }

    pub(super) fn image_parts(&self) -> impl Iterator<Item = (Rule, u8)> + '_ { self.image_parts.iter().copied() }

    pub(super) fn has_indirect_groups(&self, at: At) -> bool { self.indirect_groups.contains(&at) }

    /// In-memory bytes: the index, the key tables and the summaries (the lines are in the spool).
    pub(super) fn held_bytes(&self) -> usize {
        use std::mem::size_of;
        let index = self.index.values().map(|chunks| size_of::<(At, Chunks)>() + chunks.heap_bytes()).sum::<usize>();
        let keys = self.key_ids.len() * (size_of::<((Rule, u8, Option<wifdraw::RecordSet>), u32)>() + size_of::<(Rule, u8, &str)>())
            + self.template_ids.len() * 2 * size_of::<((Outcome, &str), u32)>()
            + self.blocker_ids.len() * 2 * size_of::<(Blocker, u32)>();
        let sites = self.table_sites.values().flat_map(BTreeMap::values)
            .map(|site| size_of::<((&str, usize), SiteSummary)>() + site.placeholders.capacity() * size_of::<(u64, u32)>()).sum::<usize>();
        let tombs = self.tombstones.values().map(|t| size_of::<(At, Vec<(Rule, u64, u32)>)>() + t.capacity() * size_of::<(Rule, u64, u32)>()).sum::<usize>();
        let spool = match &self.spool { Spool::Memory(bytes) => bytes.capacity(), Spool::File { .. } => 1 << 20 };
        let slot_tombs = self.slot_tombstones.values().map(|t| size_of::<(At, Vec<(usize, u32)>)>() + t.capacity() * size_of::<(usize, u32)>()).sum::<usize>();
        index + keys + sites + tombs + slot_tombs + spool + self.buf.capacity() + self.tail.capacity()
            + (self.image_parts.len() + self.indirect_groups.len()) * size_of::<(At, u8)>()
    }

    /// A placeholder withdrawal at `at`: lines folded before now that match (rule, instance) are not written.
    pub(super) fn forget(&mut self, at: At, rule: Rule, value: u64) {
        if let Some(chunks) = self.index.get(&at) {
            self.tombstones.entry(at).or_default().push((rule, value, chunks.len() as u32));
        }
    }

    /// A finished table probe's withdrawal of the compute slot domain line at `at`: lines folded before now are not written.
    pub(super) fn forget_slot(&mut self, at: At, resource: usize) {
        if let Some(chunks) = self.index.get(&at) {
            self.slot_tombstones.entry(at).or_default().push((resource, chunks.len() as u32));
        }
    }

    fn slot_withdrawn(&self, at: At, resource: usize, chunk: u32) -> bool {
        self.slot_tombstones.get(&at).is_some_and(|tombs| tombs.iter().any(|&(r, before)| r == resource && chunk < before))
    }

    fn withdrawn(&self, at: At, rule: Rule, value: u64, chunk: u32) -> bool {
        self.tombstones.get(&at).is_some_and(|tombs| tombs.iter().any(|&(r, v, before)| r == rule && v == value && chunk < before))
    }

    /// The slot domains the folded TableSelection lines give the frame-close fence's fallbacks, after
    /// every withdrawal. A slot none of whose folded lines remain gives nothing.
    pub(super) fn table_domains(&self, at: At) -> BTreeMap<(&'static str, usize), wifrange::selection::Domain> {
        let mut domains = BTreeMap::new();
        for (&site, summary) in self.table_sites.get(&at).into_iter().flatten() {
            let unproved = summary.unproved
                || summary.placeholders.iter().any(|&(value, chunk)| !self.withdrawn(at, TABLE_SELECTION, value, chunk));
            if !summary.known_null && !unproved {
                continue;
            }
            let domain: &mut wifrange::selection::Domain = domains.entry(site).or_default();
            if summary.known_null { domain.known(0); }
            if unproved { domain.unproved(); }
        }
        domains
    }

    pub(super) fn table_site_commands(&self) -> impl Iterator<Item = &At> + '_ { self.table_sites.keys() }

    /// Writes one ended command's checks, in order, as spool lines and frees nothing itself (the caller drops them).
    fn fold(&mut self, at: At, checks: &[Check], draw_rules: &wifdraw::RuleTable, guards: &wifdraw::GuardTable) {
        if checks.is_empty() {
            return;
        }
        let chunk = self.index.get(&at).map_or(0, Chunks::len) as u32;
        self.buf.clear();
        for check in checks {
            let (id, default_reason, _) = check.rule.metadata_with_draw(draw_rules);
            let reason = check.reason.unwrap_or(default_reason);
            let next = self.keys.len() as u32;
            let key = *self.key_ids.entry((check.rule, check.part, check.records)).or_insert_with(|| next);
            if key == next { self.keys.push((check.rule, check.part, id)); }
            let next = self.template_keys.len() as u32;
            let template = *self.template_ids.entry((check.outcome, reason)).or_insert_with(|| next);
            if template == next { self.template_keys.push((check.outcome, reason)); }
            let executable = !check.records.is_some_and(wifdraw::RecordSet::not_selected);
            let conditional = check.guard != Default::default() || check.range_guard.is_some() || check.assumption.is_some();
            let class = category(check.outcome, conditional);
            let placeholder = forgettable(check.outcome).then_some(check.value).flatten();
            if let Rule::Image(_) = check.rule {
                self.image_parts.insert((check.rule, check.part));
            }
            if check.rule == Rule::IndirectGroups {
                self.indirect_groups.insert(at);
            }
            if check.rule == TABLE_SELECTION && check.part == 0
                && let Some(site) = check.site && let Some(resource) = site.resource
            {
                let summary = self.table_sites.entry(at).or_default().entry((site.stage, resource)).or_default();
                match (check.outcome, placeholder) {
                    (Outcome::Finite { pass_bits: 0, .. }, _) => summary.known_null = true,
                    (_, Some(value)) => summary.placeholders.push((value, chunk)),
                    _ => summary.unproved = true,
                }
            }
            let probe_slot = probe_slot_of(check);
            self.tail.clear();
            write_tail(check, executable, class, reason, guards, &mut self.tail);
            self.buf.extend_from_slice(&key.to_le_bytes());
            self.buf.extend_from_slice(&template.to_le_bytes());
            self.buf.push(class.unwrap_or(NO_CATEGORY));
            self.buf.push(if executable { EXECUTABLE } else { 0 } | if placeholder.is_some() { PLACEHOLDER } else { 0 } | if probe_slot.is_some() { PROBE_SLOT } else { 0 });
            if let Some(value) = placeholder {
                self.buf.extend_from_slice(&value.to_le_bytes());
            }
            if let Some(resource) = probe_slot {
                self.buf.extend_from_slice(&(resource as u64).to_le_bytes());
            }
            self.buf.extend_from_slice(&(check.blockers.len() as u32).to_le_bytes());
            for blocker in &check.blockers {
                let next = self.blockers.len() as u32;
                let id = *self.blocker_ids.entry(*blocker).or_insert_with(|| next);
                if id == next { self.blockers.push(*blocker); }
                self.buf.extend_from_slice(&id.to_le_bytes());
            }
            self.buf.extend_from_slice(&(self.tail.len() as u32).to_le_bytes());
            self.buf.extend_from_slice(self.tail.as_bytes());
        }
        self.folded += checks.len();
        let offset = self.written;
        let len = self.buf.len() as u32;
        let buf = std::mem::take(&mut self.buf);
        self.spool.write(&buf);
        self.buf = buf;
        self.written += u64::from(len);
        match self.index.get_mut(&at) {
            Some(chunks) => chunks.push((offset, len)),
            None => { self.index.insert(at, Chunks::One(offset, len)); }
        }
    }

    /// Writes the command's folded lines in fold order, each with its occurrence and template, and adds
    /// them to the section's tables (the frame-end report's per-check work).
    pub(super) fn emit(&mut self, at: At, section: &mut CheckSection, text: &mut String) {
        let Some(chunks) = self.index.get(&at).map(Chunks::to_vec) else { return };
        self.occurrences.clear();
        self.masks.clear();
        let mut bytes = std::mem::take(&mut self.buf);
        for (chunk, (offset, len)) in chunks.into_iter().enumerate() {
            if let Err(cause) = self.spool.read(offset, len, &mut bytes) {
                // Nothing dropped silently: the command's unreadable lines are one named line.
                let _ = writeln!(text, "check_fold_lines_unreadable command={} {cause}", super::Command(at));
                section.unresolved += 1;
                continue;
            }
            let mut cursor = 0usize;
            while cursor < bytes.len() {
                let key = read_u32(&bytes, &mut cursor);
                let template_key = read_u32(&bytes, &mut cursor);
                let class = bytes[cursor];
                let flags = bytes[cursor + 1];
                cursor += 2;
                let value = (flags & PLACEHOLDER != 0).then(|| {
                    let value = u64::from_le_bytes(bytes[cursor..cursor + 8].try_into().unwrap());
                    cursor += 8;
                    value
                });
                let probe_slot = (flags & PROBE_SLOT != 0).then(|| {
                    let resource = u64::from_le_bytes(bytes[cursor..cursor + 8].try_into().unwrap()) as usize;
                    cursor += 8;
                    resource
                });
                let blockers = read_u32(&bytes, &mut cursor) as usize;
                let blocker_start = cursor;
                cursor += 4 * blockers;
                let tail_len = read_u32(&bytes, &mut cursor) as usize;
                let tail_start = cursor;
                cursor += tail_len;
                let (rule, part, id) = self.keys[key as usize];
                if let Some(value) = value && self.withdrawn(at, rule, value, chunk as u32) {
                    continue;
                }
                if let Some(resource) = probe_slot && self.slot_withdrawn(at, resource, chunk as u32) {
                    continue;
                }
                let (outcome, reason) = self.template_keys[template_key as usize];
                section.used.insert(rule);
                let occurrence = self.occurrences.entry(key).or_insert(0);
                if let Rule::WifTrans(_) = rule {
                    section.shader_visits.insert((id, reason));
                }
                let class = (class != NO_CATEGORY).then_some(class);
                if flags & EXECUTABLE != 0 && reason != "-" && let Some(class) = class {
                    *self.masks.entry(reason).or_default() |= class;
                }
                if matches!(outcome, Outcome::Residual(_) | Outcome::Unresolved(_) | Outcome::ProbeOverflow { .. }) {
                    section.unresolved += 1;
                } else {
                    section.classified += 1;
                }
                let size = section.templates.len();
                let template = *section.templates.entry((outcome, reason)).or_insert(size);
                let _ = write!(text, "check={id} part={part} occurrence={} template={template}", *occurrence);
                text.push_str(std::str::from_utf8(&bytes[tail_start..tail_start + tail_len]).expect("lines are written as UTF-8"));
                text.push('\n');
                for b in 0..blockers {
                    let mut at_byte = blocker_start + 4 * b;
                    let blocker = self.blockers[read_u32(&bytes, &mut at_byte) as usize];
                    section.reverse.entry(blocker).or_default().push((at, rule, part, *occurrence));
                }
                *occurrence += 1;
            }
        }
        self.buf = bytes;
        for (&reason, &mask) in &self.masks {
            section.reasons.entry(reason).or_default().add_mask(mask);
        }
    }
}

/// The compute slot of a table probe's slot domain line, the one `table_probe_complete` withdraws.
fn probe_slot_of(check: &Check) -> Option<usize> {
    let site = check.site?;
    (check.rule == Rule::Range(wifrange::RangeRule::TableNullSelected) && check.part == 2 && site.stage == "compute").then_some(site.resource).flatten()
}

fn read_u32(bytes: &[u8], cursor: &mut usize) -> u32 {
    let value = u32::from_le_bytes(bytes[*cursor..*cursor + 4].try_into().unwrap());
    *cursor += 4;
    value
}

/// The text of a check line after `template=`: the same fields, in the same order, the frame-end report wrote.
fn write_tail(check: &Check, executable: bool, category: Option<u8>, reason: &str, guards: &wifdraw::GuardTable, text: &mut String) {
    if let (true, Some(class)) = (executable, category) {
        let status = match class {
            1 => "failing_now",
            2 => "failing_after_assumptions",
            4 => "value_dependent",
            _ => "unresolved_or_tainted",
        };
        let _ = write!(text, " finding={status} reason={reason:?}");
    }
    if let Some(records) = check.records {
        records.write_to(text);
    }
    if let Some(native) = check.native {
        text.push_str(" survey_predicate=yes");
        native.write_branch(text);
    }
    if let Some(native) = check.image_native {
        let _ = write!(text, " native_predicate=1{}", native.branch_suffix());
    }
    match check.predicate {
        Some(wifrange::PredicateVisit::Branch { id, edge }) => {
            let _ = write!(text, " predicate={id} branch={}", edge.name());
        }
        Some(wifrange::PredicateVisit::StorageBinding { id, edge }) => {
            let _ = write!(text, " predicate={id} branch={} binding=storage_buffer", edge.name());
        }
        Some(wifrange::PredicateVisit::Probe { id, edge }) => {
            let _ = write!(text, " predicate={id} probe={}", edge.name());
        }
        Some(wifrange::PredicateVisit::Partition { id, proof }) => {
            let _ = write!(text, " predicate={id} partition={proof}");
        }
        None => {}
    }
    if check.has_native_predicate() {
        text.push_str(" native_predicate=true");
        if let Some((predicate, branch, pass)) = check.decisive_branch() {
            let _ = write!(text, " predicate={predicate} branch={branch} branch_pass={pass}");
        }
    }
    if let Some(value) = check.value {
        let _ = write!(text, " operand={value}");
    }
    if check.guard != Default::default() {
        text.push_str(" applicability=");
        for (i, guard) in guards.terms(check.guard).enumerate() {
            if i != 0 { text.push_str("&&"); }
            let _ = write!(text, "({guard})");
        }
    }
    if let Some(site) = check.site {
        if !site.stage.is_empty() { let _ = write!(text, " stage={}", site.stage); }
        if let Some(resource) = site.resource { let _ = write!(text, " slot={resource}"); }
        if let Some(row) = site.row { let _ = write!(text, " row={row}"); }
    }
    if let Some(predicate) = check.range_native {
        let _ = write!(text, " predicate={} predicate_line={}", predicate.name, predicate.source.line());
    }
    if let Some(guard) = check.range_guard {
        let _ = write!(text, " applicability={guard}");
    }
    if let Some(assumption) = check.assumption {
        let _ = write!(text, " assumption={assumption}");
    }
    if !check.blockers.is_empty() {
        text.push_str(" blockers=[");
        for blocker in &check.blockers {
            let _ = write!(text, "{};", DescribeBlocker(*blocker));
        }
        text.push(']');
    }
}

impl Scope {
    /// Commands a pending reader may still change in place: their checks stay until it has run.
    fn pinned_checks(&self) -> BTreeSet<At> {
        self.cp_completion.iter().map(|&(at, _)| at)
            .chain(self.snapshots.iter().map(|snapshot| snapshot.at))
            .chain(self.draw_snapshots.iter().map(wifdraw::indirect::Snapshot::at))
            .chain(self.table_probes.pending())
            .collect()
    }

    /// Folds every ended command's checks into the spool and frees them. At a fence `pin` keeps the
    /// commands a pending reader still changes; the report folds everything. Cost: one line format per
    /// check (the report's own work, moved), three key lookups and the spool write.
    pub(super) fn fold_checks(&mut self, pin: bool) {
        if self.checks.is_empty() {
            return;
        }
        let pins = if pin { self.pinned_checks() } else { BTreeSet::new() };
        let fold = self.check_fold.get_or_insert_with(|| Box::new(CheckFold::new(&mut self.events)));
        for (at, checks) in std::mem::take(&mut self.checks) {
            if pins.contains(&at) {
                self.checks.insert(at, checks);
            } else {
                fold.fold(at, &checks, &self.draw_rules, &self.guards);
            }
        }
    }

    /// The check records the frame holds, and their bytes with the fold's in-memory summary.
    pub(super) fn held_checks(&self) -> (usize, usize) {
        use std::mem::size_of;
        let records = self.checks.values().map(Vec::len).sum::<usize>();
        let bytes = self.checks.values().map(|checks| checks.capacity() * size_of::<Check>()
            + checks.iter().map(|check| check.blockers.capacity() * size_of::<Blocker>()).sum::<usize>()
            + size_of::<(At, Vec<Check>)>()).sum::<usize>()
            + self.check_fold.as_ref().map_or(0, |fold| fold.held_bytes());
        (records, bytes)
    }
}

/// The held path's check lines (the report before fixm4mem4), kept as the reference the fold must equal.
#[cfg(test)]
impl Scope {
    pub(super) fn held_check_lines(&self, at: &At, frame: usize, section: &mut CheckSection,
        per_reason: &mut BTreeMap<&'static str, BTreeMap<At, u8>>, text: &mut String,
    ) {
        let _ = frame;
        let mut occurrences = BTreeMap::new();
        for check in self.checks.get(at).into_iter().flatten() {
            section.used.insert(check.rule);
            let occurrence = occurrences.entry((check.rule, check.part, check.records)).or_insert(0usize);
            let (id, default_reason, _) = check.rule.metadata_with_draw(&self.draw_rules);
            let reason = check.reason.unwrap_or(default_reason);
            if let Rule::WifTrans(_) = check.rule {
                section.shader_visits.insert((id, reason));
            }
            let executable = !check.records.is_some_and(wifdraw::RecordSet::not_selected);
            let category = category(check.outcome, check.guard != Default::default() || check.range_guard.is_some() || check.assumption.is_some());
            if executable && reason != "-" && let Some(category) = category {
                *per_reason.entry(reason).or_default().entry(*at).or_default() |= category;
            }
            if matches!(check.outcome, Outcome::Residual(_) | Outcome::Unresolved(_) | Outcome::ProbeOverflow { .. }) { section.unresolved += 1; } else { section.classified += 1; }
            let size = section.templates.len();
            let template = *section.templates.entry((check.outcome, reason)).or_insert(size);
            let _ = write!(text, "check={id} part={} occurrence={} template={template}", check.part, *occurrence);
            if let (true, Some(class)) = (executable, category) {
                let status = match class {
                    1 => "failing_now",
                    2 => "failing_after_assumptions",
                    4 => "value_dependent",
                    _ => "unresolved_or_tainted",
                };
                let _ = write!(text, " finding={status} reason={reason:?}");
            }
            if let Some(records) = check.records {
                records.write_to(text);
            }
            if let Some(native) = check.native {
                text.push_str(" survey_predicate=yes");
                native.write_branch(text);
            }
            if let Some(native) = check.image_native {
                let _ = write!(text, " native_predicate=1{}", native.branch_suffix());
            }
            match check.predicate {
                Some(wifrange::PredicateVisit::Branch { id, edge }) => {
                    let _ = write!(text, " predicate={id} branch={}", edge.name());
                }
                Some(wifrange::PredicateVisit::StorageBinding { id, edge }) => {
                    let _ = write!(text, " predicate={id} branch={} binding=storage_buffer", edge.name());
                }
                Some(wifrange::PredicateVisit::Probe { id, edge }) => {
                    let _ = write!(text, " predicate={id} probe={}", edge.name());
                }
                Some(wifrange::PredicateVisit::Partition { id, proof }) => {
                    let _ = write!(text, " predicate={id} partition={proof}");
                }
                None => {}
            }
            if check.has_native_predicate() {
                text.push_str(" native_predicate=true");
                if let Some((predicate, branch, pass)) = check.decisive_branch() {
                    let _ = write!(text, " predicate={predicate} branch={branch} branch_pass={pass}");
                }
            }
            if let Some(value) = check.value {
                let _ = write!(text, " operand={value}");
            }
            if check.guard != Default::default() {
                text.push_str(" applicability=");
                for (i, guard) in self.guards.terms(check.guard).enumerate() {
                    if i != 0 { text.push_str("&&"); }
                    let _ = write!(text, "({guard})");
                }
            }
            if let Some(site) = check.site {
                if !site.stage.is_empty() { let _ = write!(text, " stage={}", site.stage); }
                if let Some(resource) = site.resource { let _ = write!(text, " slot={resource}"); }
                if let Some(row) = site.row { let _ = write!(text, " row={row}"); }
            }
            if let Some(predicate) = check.range_native {
                let _ = write!(text, " predicate={} predicate_line={}", predicate.name, predicate.source.line());
            }
            if let Some(guard) = check.range_guard {
                let _ = write!(text, " applicability={guard}");
            }
            if let Some(assumption) = check.assumption {
                let _ = write!(text, " assumption={assumption}");
            }
            if !check.blockers.is_empty() {
                text.push_str(" blockers=[");
                for blocker in &check.blockers {
                    let _ = write!(text, "{};", DescribeBlocker(*blocker));
                    section.reverse.entry(*blocker).or_default().push((*at, check.rule, check.part, *occurrence));
                }
                text.push(']');
            }
            text.push('\n');
            *occurrence += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Blocker, Check, Outcome, Policy, On, Rule, Scope, Summary, wifcomp, wifimg, wifrange};
    use crate::gpu::native_frame::compute::At;
    use crate::gpu::native_frame::issue::allwhy::{Collect, ReplayDiagnostics};

    fn at(n: u64) -> At {
        At { queue: 1, submit: n / 50, packet: 0x1000 + 16 * n, seq: n }
    }

    /// One command's checks in the held-checks test: 205 checks over a few keys and templates.
    fn command(scope: &mut Scope, n: u64) {
        for i in 0..205u64 {
            scope.check(at(n), Rule::PacketLength, (i % 7) as u8, Outcome::Exact(i % 3 != 0), Some(i));
        }
    }

    /// STEP 0 and the fix: without a fold every check stays to frame end (2,000 commands hold 410,000
    /// records); with a CP fence every 50 commands the held records never pass the 50 commands since the
    /// last fence (10,250 records) over 20,000 commands x 205 checks, and the per-command index is the only
    /// part that grows (at most 64 bytes a command, against 205 records of 800 bytes).
    #[test]
    fn fixm4mem4_held_checks_stay_flat_with_a_fence_every_50_commands() {
        let mut held = Scope::default();
        for n in 0..2_000 {
            command(&mut held, n);
            if n % 50 == 49 { held.cp_fence(Ok(())); }
        }
        assert_eq!(held.held().checks, 2_000 * 205, "without a command end nothing folds");

        let mut scope = Scope::default();
        let mut most = 0;
        let mut at_thousand = None;
        for n in 0..20_000u64 {
            command(&mut scope, n);
            if n % 50 == 49 { scope.cp_fence(Ok(())); }
            scope.command_end();
            let held = scope.held();
            most = most.max(held.checks);
            if n % 1_000 == 999 {
                assert_eq!(held.checks, 0, "a fence at command {n} left records behind");
                let (n_thousand, bytes) = *at_thousand.get_or_insert((n, held.check_bytes));
                assert!(held.check_bytes <= bytes + 64 * (n - n_thousand) as usize,
                    "check bytes grew past the index at command {n}: {} > {bytes}", held.check_bytes);
            }
        }
        assert_eq!(most, 49 * 205, "the held records are the commands since the last fence");
        assert_eq!(scope.check_fold.as_ref().unwrap().folded(), 20_000 * 205);
        eprintln!("fixm4mem4 sizes: check={} held_check_bytes_at_20000={}", std::mem::size_of::<Check>(), scope.held().check_bytes);
    }

    fn blocker(base: u64) -> Blocker {
        Blocker { source: "unrun_writer", writer: Some(7), base, len: 4, epoch: 2 }
    }

    fn site_check(rule: Rule, outcome: Outcome, value: Option<u64>, resource: usize) -> Check {
        let mut check = Check::from_predicate(rule, 0, outcome, value, None, Vec::new());
        check.site = Some(wifrange::Site { stage: "pixel", resource: Some(resource), row: None, predicate: None });
        check
    }

    /// One small frame, the same calls for both paths: guards, blockers, an image rule, table selection
    /// sites (a known null, an unproved one, placeholders a readback withdraws after the fold), a late
    /// check to a folded command, and a fence every two commands.
    fn small_frame(held_reference: bool) -> (String, usize) {
        let mut scope = Scope { held_reference, ..Scope::default() };
        let table = wifcomp::Check::TableSelection;
        for n in 0..6u64 {
            let a = at(n);
            scope.packet(a, 0xc0, 0, 4, false);
            scope.check(a, Rule::PacketLength, 0, Outcome::Exact(true), None);
            scope.named(a, Rule::Predication, 1, Outcome::Exact(false), Some(n), Some("fixture_refusal"));
            scope.guarded(a, "fixture_guard", |s| s.check(a, Rule::DispatchZero, 0, Outcome::Exact(false), Some(n)));
            scope.checks.entry(a).or_default().push(Check::from_predicate(Rule::ArgumentWriter, 0,
                Outcome::Unresolved("fixture_writer"), None, None, vec![blocker(0x100), blocker(0x200 + n)]));
            scope.check(a, Rule::Image(wifimg::CREATE_FORMAT), 0, Outcome::Exact(n % 2 == 0), None);
            scope.check(a, table.rule(), 0, Outcome::Unresolved("null_slot_selection_on_device"), Some(9));
            scope.check(a, table.rule(), 0, Outcome::Unresolved("unproved_slot_selection_on_device"), Some(10));
            let selection = Rule::Range(wifrange::RangeRule::TableSelection);
            let entries = scope.checks.entry(a).or_default();
            entries.push(site_check(selection, Outcome::Finite { encodings: 1, pass_bits: 0 }, None, 3));
            entries.push(site_check(selection, Outcome::Unresolved("device_table_words"), Some(11), 4));
            if n % 2 == 0 {
                entries.push(site_check(selection, Outcome::Exact(true), Some(1), 5));
            }
            if n == 3 {
                // A late check to a command a fence has folded keeps its occurrence order.
                scope.check(at(1), Rule::PacketLength, 0, Outcome::Exact(false), None);
            }
            if n % 2 == 1 {
                scope.cp_fence(Ok(()));
            }
            scope.command_end();
        }
        // The readback answers command 0's placeholders after its fold: their lines are withdrawn.
        super::super::table_readback::forget(&mut scope, at(0), table, 9);
        super::super::table_readback::forget(&mut scope, at(0), table, 10);
        let folded = scope.check_fold.as_ref().map_or(0, |fold| fold.folded());
        scope.fence();
        let mut report = String::new();
        let mut canonical = Collect::start(&Default::default(), 3);
        On::finish(scope, Collect::collecting(&mut canonical), &mut Summary::default(), &mut report);
        (report, folded)
    }

    /// Must change nothing: the frame's report (check= lines, templates, blockers, findings, the
    /// table fallbacks, the image catalogue lines and the coverage line) is the held path's, byte for byte.
    #[test]
    fn fixm4mem4_fence_fold_gives_the_held_report() {
        let (held, none) = small_frame(true);
        let (folded, count) = small_frame(false);
        assert_eq!(none, 0, "the held reference folds nothing");
        assert!(count > 0, "the fences folded checks");
        assert!(held.contains("check=table.select.null_selected part=2"), "{held}");
        assert!(held.contains("blocker=unrun_writer@writer=7/0x100+4/epoch=2 waiters=["), "{held}");
        assert!(held.contains("whatif_reason=\"fixture_refusal\""), "{held}");
        assert_eq!(held.lines().filter(|line| line.starts_with("check=")).count(),
            folded.lines().filter(|line| line.starts_with("check=")).count());
        if held != folded {
            for (h, f) in held.lines().zip(folded.lines()) {
                assert_eq!(h, f);
            }
        }
        assert_eq!(held, folded);
    }

    /// The lines of one command in a report: from its `command=` line to the next one.
    fn command_block<'a>(report: &'a str, n: u64) -> Vec<&'a str> {
        let head = format!("command=q1:s{}:#{n} ", n / 50, n = n);
        let mut lines = report.lines().skip_while(|line| !line.starts_with(&head));
        let first = lines.next().unwrap_or_else(|| panic!("no {head} in\n{report}"));
        std::iter::once(first).chain(lines.take_while(|line| !line.starts_with("command="))).collect()
    }

    /// fixm4mem5 (1): `canonical()`'s indirect residual after a fold. A row whose only unknown is
    /// `indirect_args_words` is blocked unless the command has an IndirectGroups check, and that check may
    /// be folded (command 0), unfolded (command 2) or pushed late to a folded command (command 3). Command 1
    /// has none, so its residual line stays; a different unknown (command 0) stays too.
    fn indirect_frame(held_reference: bool) -> (String, bool) {
        use crate::gpu::native_frame::compute::Verdict;
        use crate::hle::libs::agc_cmd::op;
        let mut scope = Scope { held_reference, ..Scope::default() };
        let mut canonical = Collect::start(&Default::default(), 3);
        for n in 0..4u64 {
            let a = at(n);
            scope.packet(a, op::DISPATCH_INDIRECT, 0, 4, false);
            scope.check(a, Rule::PacketLength, 0, Outcome::Exact(true), None);
            if n == 0 {
                for axis in 0..3u8 {
                    scope.named(a, Rule::IndirectGroups, axis, Outcome::Exact(true), Some(u64::from(axis)), None);
                }
            }
            let frame = Collect::collecting(&mut canonical);
            frame.start(a, op::DISPATCH_INDIRECT).unevaluated("indirect_args_words");
            if n == 0 {
                frame.start(a, op::DISPATCH_INDIRECT).unevaluated("other_unknown");
            }
            frame.finish(a, op::DISPATCH_INDIRECT, Verdict::Done, None, false, false);
            if n == 2 {
                scope.named(a, Rule::IndirectGroups, 0, Outcome::Exact(true), Some(0), None);
            }
            if n == 1 {
                scope.cp_fence(Ok(()));
            }
            scope.command_end();
            if n == 3 {
                // A late IndirectGroups check to command 3 itself is the unfolded path; command 1's folded
                // lines get none, which is why its residual stays.
            }
        }
        scope.fence();
        let folded_zero = scope.check_fold.as_ref().is_some_and(|fold| fold.has_indirect_groups(at(0)))
            && scope.checks.get(&at(0)).is_none_or(Vec::is_empty);
        let mut report = String::new();
        On::finish(scope, Collect::collecting(&mut canonical), &mut Summary::default(), &mut report);
        (report, folded_zero)
    }

    #[test]
    fn fixm4mem5_indirect_residual_after_a_fold_is_the_held_residual() {
        let (held, held_folded) = indirect_frame(true);
        let (folded, fold_folded) = indirect_frame(false);
        assert!(!held_folded, "the held reference folds nothing");
        assert!(fold_folded, "command 0's IndirectGroups checks were folded and freed before canonical()");
        let residual = |report: &str, n| command_block(report, n).into_iter()
            .filter(|line| line.contains("mode=unvisited")).map(str::to_owned).collect::<Vec<_>>();
        for report in [&held, &folded] {
            assert_eq!(residual(report, 0).len(), 1, "{report}");
            assert!(residual(report, 0)[0].contains("other_unknown"), "{report}");
            assert_eq!(residual(report, 1).len(), 1, "command 1 has no IndirectGroups check\n{report}");
            assert!(residual(report, 1)[0].contains("indirect_args_words"), "{report}");
            assert!(residual(report, 2).is_empty(), "unfolded IndirectGroups check\n{report}");
            assert!(residual(report, 3).len() == 1, "command 3 has none\n{report}");
        }
        assert_eq!(held, folded);
    }

    /// fixm4mem5 (2): removals that reach a command after a fence folded it. Command 0 is folded with
    /// table placeholders (values 9 and 10), a probe slot domain line (slot 3) and a second slot (4);
    /// a readback `forget` then withdraws value 9 and a finished probe withdraws slot 3 (when `removals`);
    /// a late check of the same value 9 after the `forget` stays, in a later chunk. Command 1 is not folded:
    /// the same removals take the held `retain` path.
    fn late_removal_frame(held_reference: bool, removals: bool) -> (String, usize) {
        let mut scope = Scope { held_reference, ..Scope::default() };
        let table = wifcomp::Check::TableSelection;
        for n in 0..3u64 {
            let a = at(n);
            scope.packet(a, 0xc0, 0, 4, false);
            scope.check(a, Rule::PacketLength, 0, Outcome::Exact(true), None);
            scope.check(a, table.rule(), 0, Outcome::Unresolved("device_table_address"), Some(9));
            scope.check(a, table.rule(), 0, Outcome::Unresolved("device_table_words"), Some(10));
            scope.table_slot_domain(a, 3, Outcome::Unresolved("table_slot_domain_fixture"));
            scope.table_slot_domain(a, 4, Outcome::Unresolved("table_slot_domain_fixture"));
            if n == 0 {
                scope.cp_fence(Ok(()));
            }
            scope.command_end();
        }
        let before = scope.check_fold.as_ref().map_or(0, |fold| fold.folded());
        if removals {
            // Command 0 was folded at the fence; command 1 and 2 are still held (no fence since their end).
            for n in 0..2 {
                super::super::table_readback::forget(&mut scope, at(n), table, 9);
                scope.table_probe_complete(at(n), 3);
            }
            // A late check of the withdrawn value, after the withdrawal, is a new line.
            scope.check(at(0), table.rule(), 0, Outcome::Unresolved("device_table_address"), Some(9));
            scope.cp_fence(Ok(()));
            scope.command_end();
        }
        scope.fence();
        let mut report = String::new();
        let mut canonical = Collect::start(&Default::default(), 3);
        On::finish(scope, Collect::collecting(&mut canonical), &mut Summary::default(), &mut report);
        (report, before)
    }

    #[test]
    fn fixm4mem5_late_removals_on_folded_commands_are_the_held_removals() {
        let count = |report: &str, n, needle: &str| command_block(report, n).into_iter().filter(|line| line.contains(needle)).count();
        // Control, must change nothing: no removal, the fold's report is the held one and carries every line.
        let (held, _) = late_removal_frame(true, false);
        let (folded, before) = late_removal_frame(false, false);
        assert!(before > 0, "command 0 was folded");
        assert_eq!(held, folded);
        assert_eq!(count(&folded, 0, "operand=9"), 1, "{folded}");
        assert_eq!(count(&folded, 0, "slot=3"), 1, "{folded}");
        assert_eq!(count(&folded, 0, "slot=4"), 1, "{folded}");

        let (held, _) = late_removal_frame(true, true);
        let (folded, _) = late_removal_frame(false, true);
        for report in [&held, &folded] {
            // Command 0 (folded) and command 1 (held): value 9 and slot 3 are withdrawn, the rest stays.
            for n in [0, 1] {
                let late = usize::from(n == 0);
                assert_eq!(count(report, n, "operand=9"), late, "command {n}\n{report}");
                assert_eq!(count(report, n, "operand=10"), 1, "command {n}\n{report}");
                assert_eq!(count(report, n, "slot=3"), 0, "command {n}\n{report}");
                assert_eq!(count(report, n, "slot=4"), 1, "command {n}\n{report}");
            }
            // Command 2 had no removal.
            assert_eq!(count(report, 2, "operand=9"), 1, "{report}");
            assert_eq!(count(report, 2, "slot=3"), 1, "{report}");
            assert!(!report.contains("check_fold_late_removal"), "{report}");
        }
        assert_eq!(held, folded);
    }
}
