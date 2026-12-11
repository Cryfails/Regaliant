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
//! fixm4mem6: the fold runs at every command end, not only after a CP fence (1-1 and 4-2 ran thousands
//! of commands between two fences and held every record). No command is pinned: a CP completion visit,
//! the one check a later fence changes in place, is a deferred line (its `Check` until the fence, then
//! its encoded record); an argument snapshot reads the IndirectGroups blockers summary; draw snapshots
//! and table probes only append, and their removals are tombstones. The report writes every unresolved
//! line and finding in full and CHECK_LINE_SAMPLES lines per (check, part, template) of the rest, with
//! a per-site summary and a named `check_site_samples_capped` line; the totals count every line.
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
    /// fixm4mem6: the summarised lines per (check, part, template).
    pub(super) sites: BTreeMap<(&'static str, u8, usize), SiteLines>,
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
    /// fixm4mem6: the lines whose check a pending in-place reader still changes (a CP completion
    /// slot until its fence). The spool holds a DEFERRED record naming the entry; the entry holds the
    /// one `Check` until the reader runs, then only its encoded line.
    deferred: Vec<Deferred>,
    /// fixm4mem6: per (command, axis) the blockers of the command's first IndirectGroups check, the one
    /// value an argument snapshot's frame-close finish reads from an earlier check.
    indirect_blockers: BTreeMap<(At, u8), Vec<Blocker>>,
}

/// A deferred line: the check while its reader is pending (with its command and chunk), then its encoded record.
enum Deferred {
    Pending(Box<Check>, At, u32),
    Encoded(Vec<u8>),
}

impl CheckFold {
    fn new(events: &mut BTreeSet<String>) -> Self {
        let (spool, written) = Spool::new(events);
        Self {
            spool, written, index: BTreeMap::new(), key_ids: BTreeMap::new(), keys: Vec::new(),
            template_ids: BTreeMap::new(), template_keys: Vec::new(), blocker_ids: BTreeMap::new(), blockers: Vec::new(),
            image_parts: BTreeSet::new(), indirect_groups: BTreeSet::new(), table_sites: BTreeMap::new(),
            tombstones: BTreeMap::new(), slot_tombstones: BTreeMap::new(), folded: 0, buf: Vec::new(), tail: String::new(),
            masks: BTreeMap::new(), occurrences: BTreeMap::new(), deferred: Vec::new(), indirect_blockers: BTreeMap::new(),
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
            + self.deferred_bytes().1
            + self.indirect_blockers.values().map(|b| size_of::<((At, u8), Vec<Blocker>)>() + b.capacity() * size_of::<Blocker>()).sum::<usize>()
    }

    /// The deferred lines still pending (one `Check` each) and the bytes of every deferred entry.
    pub(super) fn deferred_bytes(&self) -> (usize, usize) {
        use std::mem::size_of;
        let pending = self.deferred.iter().filter(|d| matches!(d, Deferred::Pending(..))).count();
        let bytes = self.deferred.capacity() * size_of::<Deferred>() + self.deferred.iter().map(|d| match d {
            Deferred::Pending(check, ..) => size_of::<Check>() + check.blockers.capacity() * size_of::<Blocker>(),
            Deferred::Encoded(bytes) => bytes.capacity(),
        }).sum::<usize>();
        (pending, bytes)
    }

    /// The blockers of the command's first folded IndirectGroups check of `axis` (an argument snapshot's read).
    pub(super) fn indirect_blockers(&self, at: At, axis: u8) -> Option<&Vec<Blocker>> {
        self.indirect_blockers.get(&(at, axis))
    }

    /// A deferred line's reader has run: its check takes `outcome` and is encoded; the record is freed.
    pub(super) fn resolve_deferred(&mut self, id: u32, outcome: Outcome, draw_rules: &wifdraw::RuleTable, guards: &wifdraw::GuardTable) {
        let Some(entry) = self.deferred.get_mut(id as usize) else { return };
        let Deferred::Pending(..) = entry else { return };
        let Deferred::Pending(mut check, at, chunk) = std::mem::replace(entry, Deferred::Encoded(Vec::new())) else { unreachable!() };
        check.outcome = outcome;
        let mut bytes = Vec::new();
        self.encode(at, chunk, &check, draw_rules, guards, &mut bytes);
        bytes.shrink_to_fit();
        self.deferred[id as usize] = Deferred::Encoded(bytes);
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

    /// Writes one ended command's checks, in order, as spool lines and frees nothing itself (the caller
    /// drops them). The checks at `deferred` (indices, ascending) are a pending reader's: each is a
    /// DEFERRED record and its id is returned in the same order.
    fn fold(&mut self, at: At, checks: Vec<Check>, deferred: &[usize], draw_rules: &wifdraw::RuleTable, guards: &wifdraw::GuardTable) -> Vec<u32> {
        let mut ids = Vec::new();
        if checks.is_empty() {
            return ids;
        }
        let chunk = self.index.get(&at).map_or(0, Chunks::len) as u32;
        let mut buf = std::mem::take(&mut self.buf);
        buf.clear();
        self.folded += checks.len();
        for (index, check) in checks.into_iter().enumerate() {
            if deferred.binary_search(&index).is_ok() {
                let id = self.deferred.len() as u32;
                self.deferred.push(Deferred::Pending(Box::new(check), at, chunk));
                buf.extend_from_slice(&u32::MAX.to_le_bytes());
                buf.extend_from_slice(&id.to_le_bytes());
                ids.push(id);
            } else {
                self.encode(at, chunk, &check, draw_rules, guards, &mut buf);
            }
        }
        let offset = self.written;
        let len = buf.len() as u32;
        self.spool.write(&buf);
        self.buf = buf;
        self.written += u64::from(len);
        match self.index.get_mut(&at) {
            Some(chunks) => chunks.push((offset, len)),
            None => { self.index.insert(at, Chunks::One(offset, len)); }
        }
        ids
    }

    /// One check's spool record (its key, template, category, flags, operands, blockers and line tail),
    /// and the summaries a later reader needs from it.
    fn encode(&mut self, at: At, chunk: u32, check: &Check, draw_rules: &wifdraw::RuleTable, guards: &wifdraw::GuardTable, buf: &mut Vec<u8>) {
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
            self.indirect_blockers.entry((at, check.part)).or_insert_with(|| check.blockers.clone());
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
        buf.extend_from_slice(&key.to_le_bytes());
        buf.extend_from_slice(&template.to_le_bytes());
        buf.push(class.unwrap_or(NO_CATEGORY));
        buf.push(if executable { EXECUTABLE } else { 0 } | if placeholder.is_some() { PLACEHOLDER } else { 0 } | if probe_slot.is_some() { PROBE_SLOT } else { 0 });
        if let Some(value) = placeholder {
            buf.extend_from_slice(&value.to_le_bytes());
        }
        if let Some(resource) = probe_slot {
            buf.extend_from_slice(&(resource as u64).to_le_bytes());
        }
        buf.extend_from_slice(&(check.blockers.len() as u32).to_le_bytes());
        for blocker in &check.blockers {
            let next = self.blockers.len() as u32;
            let id = *self.blocker_ids.entry(*blocker).or_insert_with(|| next);
            if id == next { self.blockers.push(*blocker); }
            buf.extend_from_slice(&id.to_le_bytes());
        }
        buf.extend_from_slice(&(self.tail.len() as u32).to_le_bytes());
        buf.extend_from_slice(self.tail.as_bytes());
    }

    /// Writes the command's folded lines in fold order, each with its occurrence and template, and adds
    /// them to the section's tables (the frame-end report's per-check work).
    pub(super) fn emit(&mut self, at: At, section: &mut CheckSection, text: &mut String) {
        let Some(chunks) = self.index.get(&at).map(Chunks::to_vec) else { return };
        self.occurrences.clear();
        self.masks.clear();
        let mut bytes = std::mem::take(&mut self.buf);
        let mut one = Vec::new();
        for (chunk, (offset, len)) in chunks.into_iter().enumerate() {
            if let Err(cause) = self.spool.read(offset, len, &mut bytes) {
                // Nothing dropped silently: the command's unreadable lines are one named line.
                let _ = writeln!(text, "check_fold_lines_unreadable command={} {cause}", super::Command(at));
                section.unresolved += 1;
                continue;
            }
            let mut cursor = 0usize;
            while cursor < bytes.len() {
                if bytes[cursor..cursor + 4] == u32::MAX.to_le_bytes() {
                    cursor += 4;
                    let id = read_u32(&bytes, &mut cursor) as usize;
                    match self.deferred.get(id) {
                        Some(Deferred::Encoded(record)) => {
                            one.clone_from(record);
                            let mut at_record = 0;
                            self.emit_record(at, chunk as u32, &one, &mut at_record, section, text);
                        }
                        _ => {
                            // Settled before the report (fold_checks); a missing one is a named line, never dropped.
                            let _ = writeln!(text, "check_fold_deferred_unsettled command={} id={id}", super::Command(at));
                            section.unresolved += 1;
                        }
                    }
                } else {
                    self.emit_record(at, chunk as u32, &bytes, &mut cursor, section, text);
                }
            }
        }
        self.buf = bytes;
        for (&reason, &mask) in &self.masks {
            section.reasons.entry(reason).or_default().add_mask(mask);
        }
    }

    /// One spool record at `cursor`: its line (or its site summary count), occurrence, template and tables.
    fn emit_record(&mut self, at: At, chunk: u32, bytes: &[u8], cursor: &mut usize, section: &mut CheckSection, text: &mut String) {
        let key = read_u32(bytes, cursor);
        let template_key = read_u32(bytes, cursor);
        let class = bytes[*cursor];
        let flags = bytes[*cursor + 1];
        *cursor += 2;
        let value = (flags & PLACEHOLDER != 0).then(|| {
            let value = u64::from_le_bytes(bytes[*cursor..*cursor + 8].try_into().unwrap());
            *cursor += 8;
            value
        });
        let probe_slot = (flags & PROBE_SLOT != 0).then(|| {
            let resource = u64::from_le_bytes(bytes[*cursor..*cursor + 8].try_into().unwrap()) as usize;
            *cursor += 8;
            resource
        });
        let blockers = read_u32(bytes, cursor) as usize;
        let blocker_start = *cursor;
        *cursor += 4 * blockers;
        let tail_len = read_u32(bytes, cursor) as usize;
        let tail_start = *cursor;
        *cursor += tail_len;
        let (rule, part, id) = self.keys[key as usize];
        if let Some(value) = value && self.withdrawn(at, rule, value, chunk) {
            return;
        }
        if let Some(resource) = probe_slot && self.slot_withdrawn(at, resource, chunk) {
            return;
        }
        let (outcome, reason) = self.template_keys[template_key as usize];
        section.used.insert(rule);
        let occurrence = self.occurrences.entry(key).or_insert(0);
        if let Rule::WifTrans(_) = rule {
            section.shader_visits.insert((id, reason));
        }
        let class = (class != NO_CATEGORY).then_some(class);
        let executable = flags & EXECUTABLE != 0;
        if executable && reason != "-" && let Some(class) = class {
            *self.masks.entry(reason).or_default() |= class;
        }
        let unresolved = unresolved_outcome(outcome);
        if unresolved {
            section.unresolved += 1;
        } else {
            section.classified += 1;
        }
        let size = section.templates.len();
        let template = *section.templates.entry((outcome, reason)).or_insert(size);
        if section.admit(id, part, template, at, *occurrence, unresolved || (executable && class.is_some())) {
            let _ = write!(text, "check={id} part={part} occurrence={} template={template}", *occurrence);
            text.push_str(std::str::from_utf8(&bytes[tail_start..tail_start + tail_len]).expect("lines are written as UTF-8"));
            text.push('\n');
        }
        for b in 0..blockers {
            let mut at_byte = blocker_start + 4 * b;
            let blocker = self.blockers[read_u32(bytes, &mut at_byte) as usize];
            section.reverse.entry(blocker).or_default().push((at, rule, part, *occurrence));
        }
        *occurrence += 1;
    }

    /// Every deferred line still pending (no reader came before the report) is encoded as it stands.
    fn settle_deferred(&mut self, draw_rules: &wifdraw::RuleTable, guards: &wifdraw::GuardTable) {
        for id in 0..self.deferred.len() {
            if let Deferred::Pending(check, ..) = &self.deferred[id] {
                let outcome = check.outcome;
                self.resolve_deferred(id as u32, outcome, draw_rules, guards);
            }
        }
    }
}

/// The outcomes the report counts as unresolved (always written in full).
fn unresolved_outcome(outcome: Outcome) -> bool {
    matches!(outcome, Outcome::Residual(_) | Outcome::Unresolved(_) | Outcome::ProbeOverflow { .. })
}

/// fixm4mem6: full check lines kept per (check, part, template) for lines that are neither unresolved
/// nor a finding; the rest are counted in the site summary and named in `check_site_samples_capped`.
pub(super) const CHECK_LINE_SAMPLES: usize = 8;

/// One (check, part, template)'s summarised lines: how many, how many written in full, the first.
pub(super) struct SiteLines {
    pub(super) count: usize,
    pub(super) written: usize,
    pub(super) first: (At, usize),
}

impl CheckSection {
    /// Whether a check line is written in full. Unresolved lines and findings always are; any other
    /// line is counted per (check, part, template) and written while under CHECK_LINE_SAMPLES.
    pub(super) fn admit(&mut self, id: &'static str, part: u8, template: usize, at: At, occurrence: usize, full: bool) -> bool {
        if full {
            return true;
        }
        let site = self.sites.entry((id, part, template)).or_insert(SiteLines { count: 0, written: 0, first: (at, occurrence) });
        site.count += 1;
        if site.written < CHECK_LINE_SAMPLES {
            site.written += 1;
            true
        } else {
            false
        }
    }

    /// The per-site summary lines, the named capped lines and one total line.
    pub(super) fn write_sites(sites: &BTreeMap<(&'static str, u8, usize), SiteLines>, text: &mut String) {
        let (mut lines, mut written) = (0usize, 0usize);
        for (&(id, part, template), site) in sites {
            lines += site.count;
            written += site.written;
            let _ = writeln!(text, "check_site_summary={id} part={part} template={template} count={} written={} first_command={} first_occurrence={}",
                site.count, site.written, super::Command(site.first.0), site.first.1);
            if site.count > site.written {
                let _ = writeln!(text, "check_site_samples_capped={id} part={part} template={template} dropped={} cap={CHECK_LINE_SAMPLES}",
                    site.count - site.written);
            }
        }
        let _ = writeln!(text, "check_lines_summarised sites={} lines={lines} written={written} capped={}", sites.len(), lines - written);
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

/// Where a CP completion visit is until its fence: an index in the command's held checks, or a deferred line.
#[derive(Clone, Copy, Debug)]
pub(super) enum CpSlot {
    Held(usize),
    Folded(u32),
}

impl Scope {
    /// fixm4mem6: folds every ended command's checks into the spool and frees them, at every command end
    /// (fixm4mem4 folded only after a CP fence, so 1-1 and 4-2 held every record between fences). No
    /// command is pinned: a CP completion visit, the one check its fence still changes in place, becomes
    /// a deferred line (one `Check` until the fence); an argument snapshot reads the IndirectGroups
    /// blockers summary; draw snapshots and table probes only append, and their removals are tombstones.
    /// At the report (`last`) every deferred line still pending is encoded as it stands. Cost: one line
    /// format per check (the report's own work, moved), three key lookups and the spool write.
    pub(super) fn fold_checks(&mut self, last: bool) {
        if !self.checks.is_empty() {
            let fold = self.check_fold.get_or_insert_with(|| Box::new(CheckFold::new(&mut self.events)));
            let mut deferred = Vec::new();
            for (at, checks) in std::mem::take(&mut self.checks) {
                deferred.clear();
                deferred.extend(self.cp_completion.iter().filter_map(|&(a, slot)| match slot {
                    CpSlot::Held(index) if a == at => Some(index),
                    _ => None,
                }));
                deferred.sort_unstable();
                let ids = fold.fold(at, checks, &deferred, &self.draw_rules, &self.guards);
                if !ids.is_empty() {
                    let mut ids = deferred.iter().copied().zip(ids).collect::<BTreeMap<_, _>>();
                    for (a, slot) in &mut self.cp_completion {
                        if let CpSlot::Held(index) = *slot && *a == at && let Some(id) = ids.remove(&index) {
                            *slot = CpSlot::Folded(id);
                        }
                    }
                }
            }
        }
        if last && let Some(fold) = self.check_fold.as_mut() {
            fold.settle_deferred(&self.draw_rules, &self.guards);
        }
    }

    /// fixm4mem6: the rest of the run-all memory the frame holds per command, as named buckets after the
    /// whatif_held line's counts (entry sizes, without the map nodes' own overhead), the check spool's
    /// bytes on disk, and the process's committed private bytes (what the allocator kept after a free is
    /// that figure less every bucket and the strict path's own memory). Cost: O(commands) per 1,000 commands.
    pub(super) fn other_held(&self, text: &mut String) {
        use std::mem::size_of;
        let canonical = self.canonical.len() * size_of::<(At, (Option<super::Verdict>, Option<String>))>()
            + self.canonical.values().map(|(_, first)| first.as_ref().map_or(0, String::capacity)).sum::<usize>();
        let residual = self.residual.values().map(|set| size_of::<(At, BTreeSet<String>)>()
            + set.iter().map(|name| size_of::<String>() + name.capacity()).sum::<usize>()).sum::<usize>();
        let events = self.events.iter().map(|name| size_of::<String>() + name.capacity()).sum::<usize>();
        let snapshots = self.snapshots.capacity() * size_of::<super::Snapshot>()
            + self.draw_snapshots.capacity() * size_of::<wifdraw::indirect::Snapshot>();
        let proof_shapes = self.proof_shapes.values().map(|v| size_of::<((u64, u64, u16), Vec<super::wifcomp::ProofVisit>)>()
            + v.capacity() * size_of::<super::wifcomp::ProofVisit>()).sum::<usize>();
        let table_refusals = self.table_refusals.values().map(|v| size_of::<((u32, u64), Vec<crate::gpu::native_frame::ring::TableRefusal>)>()
            + v.capacity() * size_of::<crate::gpu::native_frame::ring::TableRefusal>()).sum::<usize>();
        let (deferred, deferred_bytes, spool) = self.check_fold.as_ref()
            .map_or((0, 0, 0), |fold| { let (n, b) = fold.deferred_bytes(); (n, b, fold.written) });
        let _ = write!(text, " packets={} packet_bytes={} canonical_bytes={canonical} residual_bytes={residual} tails={} events_bytes={events} \
            image_visits_bytes={} snapshot_bytes={snapshots} cp_completions={} proof_shape_bytes={proof_shapes} early_indirect={} \
            table_refusal_bytes={table_refusals} table_slots={} game_memory_commands={} deferred_checks={deferred} deferred_bytes={deferred_bytes} \
            check_spool_bytes={spool} private={}",
            self.packets.len(), self.packets.len() * size_of::<(At, super::Packet)>(), self.tails.len(),
            self.image_visits.capacity() * size_of::<super::wifimg::Visit>(), self.cp_completion.len(),
            self.early_indirect.len(), self.table_slots_observed.len(), self.game_memory.commands(),
            crate::gpu::compbench::private_bytes());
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
            let unresolved = unresolved_outcome(check.outcome);
            if unresolved { section.unresolved += 1; } else { section.classified += 1; }
            let size = section.templates.len();
            let template = *section.templates.entry((check.outcome, reason)).or_insert(size);
            let admitted = section.admit(id, check.part, template, *at, *occurrence, unresolved || (executable && category.is_some()));
            let line_start = text.len();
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
            if !admitted {
                text.truncate(line_start);
            }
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

    /// fixm4mem6 STEP 1, the 1-1 pattern: 20,000 commands of 205 checks with no CP fence among them (1-1
    /// ran commands 6,000 to 14,000 without one and its held checks rose 3.2 GB per 1,000 commands), every
    /// 100th command leaves a CP completion visit pending that no fence answers until the end, and every
    /// 50th has an IndirectGroups check (an argument snapshot's read). The held reference grows by 205
    /// records a command; fixm4mem4's fold waited for a fence, so it held the same. The fold at each
    /// command end holds no record after it, the pending visits are deferred lines (one `Check` each,
    /// named in deferred_checks), and the summary grows by at most 64 bytes a command plus the deferred.
    #[test]
    fn fixm4mem6_checks_stay_flat_with_no_fence_and_pending_readers() {
        let run = |held_reference: bool, commands: u64, mut each: Box<dyn FnMut(&Scope, u64)>| {
            let mut scope = Scope { held_reference, ..Scope::default() };
            for n in 0..commands {
                command(&mut scope, n);
                if n % 100 == 0 {
                    scope.cp_completion(at(n), Outcome::Unresolved("cp_completion_pending"));
                }
                if n % 50 == 0 {
                    scope.named(at(n), Rule::IndirectGroups, 0, Outcome::Exact(true), Some(1), None);
                }
                scope.command_end();
                each(&scope, n);
            }
            scope
        };
        let held = run(true, 2_000, Box::new(|_, _| {}));
        assert_eq!(held.held().checks, 2_000 * 205 + 20 + 40, "the held path keeps every record");

        let mut first = None;
        let scope = run(false, 20_000, Box::new(move |scope, n| {
            let held = scope.held();
            assert_eq!(held.checks, 0, "a record outlived its command end at command {n}");
            if n % 1_000 == 999 {
                let (n0, bytes0) = *first.get_or_insert((n, held.check_bytes));
                let deferred = scope.check_fold.as_ref().unwrap().deferred_bytes().1;
                assert!(held.check_bytes <= bytes0 + 64 * (n - n0) as usize + deferred,
                    "check bytes grew past the index at command {n}: {} > {bytes0} + deferred {deferred}", held.check_bytes);
            }
        }));
        let fold = scope.check_fold.as_ref().unwrap();
        assert_eq!(fold.folded(), 20_000 * 205 + 200 + 400);
        assert_eq!(fold.deferred_bytes().0, 200, "every unanswered CP completion is one deferred line");
        assert_eq!(fold.indirect_blockers(at(50), 0), Some(&Vec::new()));
        let mut other = String::new();
        scope.other_held(&mut other);
        assert!(other.contains(" deferred_checks=200 ") && other.contains(" cp_completions=200 ") && other.contains(" private="), "{other}");
        eprintln!("fixm4mem6 sizes: check={} held_check_bytes_at_20000={} other:{other}", std::mem::size_of::<Check>(), scope.held().check_bytes);
    }

    /// fixm4mem6 must change nothing: a CP fence resolves a deferred visit as the held path's in-place
    /// write does, and one no fence answers is written as it stands; the argument snapshot's blockers
    /// summary is the first IndirectGroups check's, folded or held.
    #[test]
    fn fixm4mem6_deferred_cp_completion_and_snapshot_blockers_are_the_held_ones() {
        let frame = |held_reference: bool| {
            let mut scope = Scope { held_reference, ..Scope::default() };
            for n in 0..4u64 {
                let a = at(n);
                scope.packet(a, 0xc0, 0, 4, false);
                scope.check(a, Rule::PacketLength, 0, Outcome::Exact(true), None);
                scope.cp_completion(a, Outcome::Unresolved("cp_completion_pending"));
                scope.check(a, Rule::PacketLength, 1, Outcome::Exact(true), None);
                if n == 1 {
                    scope.cp_fence(Ok(()));
                }
                if n == 2 {
                    scope.cp_fence(Err("vk_wait_failed"));
                }
                scope.command_end();
            }
            scope.fence();
            let mut report = String::new();
            let mut canonical = Collect::start(&Default::default(), 3);
            On::finish(scope, Collect::collecting(&mut canonical), &mut Summary::default(), &mut report);
            report
        };
        let held = frame(true);
        let folded = frame(false);
        assert!(held.contains("vk_wait_failed"), "{held}");
        assert!(held.contains("cp_completion_pending"), "command 3 has no fence\n{held}");
        assert_eq!(held, folded);

        let mut scope = Scope::default();
        let a = at(7);
        scope.checks.entry(a).or_default().push(Check::from_predicate(Rule::IndirectGroups, 1, Outcome::Exact(true), Some(2), None, vec![blocker(0x40)]));
        scope.command_end();
        scope.checks.entry(a).or_default().push(Check::from_predicate(Rule::IndirectGroups, 1, Outcome::Exact(true), Some(2), None, vec![blocker(0x80)]));
        scope.command_end();
        assert_eq!(scope.check_fold.as_ref().unwrap().indirect_blockers(a, 1), Some(&vec![blocker(0x40)]), "the first check's blockers");
        assert_eq!(scope.check_fold.as_ref().unwrap().indirect_blockers(a, 0), None);
    }

    /// fixm4mem6: lines that are neither unresolved nor a finding are written CHECK_LINE_SAMPLES times per
    /// (check, part, template) and counted in the site summary; unresolved lines and findings are all
    /// written; the classified and unresolved totals count every line (held and fold paths alike).
    #[test]
    fn fixm4mem6_check_lines_summarised_per_site_with_totals_unchanged() {
        let frame = |held_reference: bool| {
            let mut scope = Scope { held_reference, ..Scope::default() };
            for n in 0..5u64 {
                let a = at(n);
                scope.packet(a, 0xc0, 0, 4, false);
                for i in 0..10u64 {
                    scope.check(a, Rule::PacketLength, 0, Outcome::Exact(true), Some(i));
                }
                scope.check(a, Rule::PacketLength, 1, Outcome::Unresolved("fixture_unresolved"), Some(n));
                scope.named(a, Rule::Predication, 1, Outcome::Exact(false), Some(n), Some("fixture_refusal"));
                scope.command_end();
            }
            scope.fence();
            let mut report = String::new();
            let mut canonical = Collect::start(&Default::default(), 3);
            On::finish(scope, Collect::collecting(&mut canonical), &mut Summary::default(), &mut report);
            report
        };
        let held = frame(true);
        let folded = frame(false);
        assert_eq!(held, folded);
        let lines = |needle: &str| folded.lines().filter(|line| line.starts_with("check=") && line.contains(needle)).count();
        // `packet` adds one packet.payload part=0 line a command (template 0, 5 lines, under the cap).
        assert_eq!(lines("part=0 occurrence=0 template=0"), 5, "{folded}");
        assert_eq!(folded.lines().filter(|line| line.starts_with("check=") && line.contains("part=0 ") && line.contains(" template=1")).count(),
            super::CHECK_LINE_SAMPLES, "{folded}");
        assert_eq!(lines("part=1 "), 10, "every unresolved line and finding is written\n{folded}");
        assert!(folded.contains("part=0 template=1 count=50 written=8 first_command=q1:s0:#0 first_occurrence=1"), "{folded}");
        assert!(folded.contains("dropped=42 cap=8"), "{folded}");
        assert!(folded.contains("check_lines_summarised sites=2 lines=55 written=13 capped=42"), "{folded}");
        let classified = |report: &str| report.lines().find(|line| line.starts_with("coverage catalog=")).unwrap()
            .split(' ').find(|f| f.starts_with("classified=")).unwrap()[11..].parse::<usize>().unwrap();
        let unresolved = |report: &str| report.lines().find(|line| line.starts_with("coverage catalog=")).unwrap()
            .split(' ').find(|f| f.starts_with("unresolved=")).unwrap()[11..].parse::<usize>().unwrap();
        // 50 passing + 5 refusals classified, 5 unresolved lines (plus the frame's own open rows, the same in both).
        assert!(classified(&folded) >= 55, "{folded}");
        assert_eq!(classified(&held), classified(&folded));
        assert_eq!(unresolved(&held), unresolved(&folded));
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
            // fixm4mem6: every command was folded at its end; the removals reach them through tombstones.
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
