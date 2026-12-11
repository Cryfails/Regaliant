//! Frame-end audit of the original sealed evaluations supplied by replay.

use super::{
    AuditMode, Count, Direction, Evidence, Proofs, Row, admit, admit_binding, append_count,
    catalogues, display_key, nonempty, provenance_valid, valid_absence, valid_domain,
};
use rdna::seal::registry::{self, Entry, ExpectedOutcome};
use rdna::seal::{Input, InputKind, Occurrence, Provenance, RowKey, Run, WitnessBatch};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;
use std::sync::OnceLock;

pub(crate) struct Registry {
    rows: BTreeMap<RowKey<'static>, (Row<'static>, Vec<Entry<'static>>)>,
    branches: BTreeMap<(RowKey<'static>, &'static str), Vec<usize>>,
}

impl Registry {
    pub(crate) fn rows(&self) -> impl Iterator<Item = Row<'static>> + '_ {
        self.rows.values().map(|(row, _)| *row)
    }

    pub(crate) fn new(
        rows: impl IntoIterator<Item = Row<'static>>,
        entries: impl IntoIterator<Item = Entry<'static>>,
    ) -> Result<Self, String> {
        let mut by_key = BTreeMap::new();
        for row in rows {
            if by_key.insert(row.key, (row, Vec::new())).is_some() {
                return Err(format!("duplicate catalogue key {}", display_key(row.key)));
            }
        }
        let mut branches = BTreeMap::<_, Vec<_>>::new();
        for entry in entries {
            let (row, bindings) = by_key.get_mut(&entry.row).ok_or_else(|| {
                format!(
                    "crosswalk key missing from catalogue: {}",
                    display_key(entry.row)
                )
            })?;
            if !row.kinds.split('/').any(|kind| kind == entry.kind.code()) {
                return Err(format!(
                    "{} | crosswalk uses kinds outside the catalogue prescription",
                    display_key(entry.row)
                ));
            }
            branches
                .entry((entry.row, entry.binding.branch))
                .or_default()
                .push(bindings.len());
            bindings.push(entry);
        }
        Ok(Self {
            rows: by_key,
            branches,
        })
    }
}

// Release replay is self-contained. The independent roster reconciliation
// and executable retirement proofs remain in all_five_catalogues_use_one_audit.
macro_rules! catalogue {
    ($family:literal) => {
        (
            include_str!(concat!(
                "../gpu/native_frame/issue/allwhy/catalogue/",
                $family,
                ".tsv"
            )),
            include_str!(concat!(
                "../gpu/native_frame/issue/allwhy/catalogue/",
                $family,
                ".seal.tsv"
            )),
        )
    };
}
pub(crate) fn registry() -> Result<&'static Registry, &'static str> {
    static REGISTRY: OnceLock<Result<Registry, String>> = OnceLock::new();
    const SOURCES: [(&str, &str); 5] = [
        catalogue!("wifcomp"),
        catalogue!("wifdraw"),
        catalogue!("wifimg"),
        catalogue!("wifrange"),
        catalogue!("wiftrans"),
    ];
    REGISTRY
        .get_or_init(|| {
            let mut rows = Vec::new();
            let mut entries = Vec::new();
            for (family, (catalogue, crosswalk)) in catalogues::FAMILIES.into_iter().zip(SOURCES) {
                rows.extend(catalogues::parse(family, catalogue)?);
                entries.extend(registry::parse(family, crosswalk)?);
            }
            Registry::new(rows, entries)
        })
        .as_ref()
        .map_err(String::as_str)
}

fn provider(row: RowKey<'_>, kind: InputKind) -> &'static str {
    match (row.family, row.check, kind) {
        (
            "wifrange",
            "table.read.selected_slot"
            | "table.select.index_domain"
            | "table.select.index_rejected"
            | "table.select.null_selected",
            _,
        ) => "fenced_shader_lookup",
        ("wifcomp", "dispatch.resource.table_selection", _) => "fenced_shader_lookup",
        (
            "wifrange" | "wifcomp",
            "table.read.address"
            | "table.read.words"
            | "dispatch.resource.table_address"
            | "dispatch.resource.table_words",
            _,
        ) => "replay_table_resolver",
        (_, _, InputKind::Tainted) => "ordered_replay_writer",
        ("wifrange", _, _) => "native_range_operand",
        ("wiftrans", _, _) if row.owner.starts_with("crates/rdna/") => "native_shader_translation",
        ("wiftrans", _, _) => "native_reader_or_stage",
        ("wifimg", _, _) => "native_image_or_fence",
        ("wifdraw", _, _) => "native_draw",
        ("wifcomp", _, _) => "native_dispatch_or_cp",
        _ => "native_command",
    }
}

#[derive(Clone, Copy)]
pub(crate) struct TranslationUse {
    pub(crate) command: Option<u64>,
    pub(crate) stage: rdna::translate::Stage,
    pub(crate) program: u64,
    pub(crate) specialization: u64,
    pub(crate) result: Option<u64>,
}

struct Expected<'a> {
    input: &'a Input,
    matched: bool,
}

#[derive(Default)]
struct Observed {
    count: usize,
    kinds: BTreeSet<&'static str>,
}

type Instance = (RowKey<'static>, u64, u64, u64);

fn instance(input: &Input) -> Instance {
    let Occurrence {
        command,
        version,
        generation,
    } = input.occurrence;
    (input.row, command, version, generation)
}

pub(crate) struct Frame<'a> {
    registry: &'a Registry,
    expected: BTreeMap<Instance, Vec<Expected<'a>>>,
    observed: BTreeMap<RowKey<'static>, Observed>,
    covered: BTreeMap<RowKey<'static>, BTreeSet<usize>>,
    /// Registered stop arms taken over an absent operand, awaiting its proof.
    absent_stops: BTreeMap<RowKey<'static>, BTreeSet<usize>>,
    faulted_rows: BTreeSet<RowKey<'static>>,
    counts: BTreeMap<&'static str, usize>,
    attempts: usize,
    batches: usize,
    /// The report file's spool: the event lines go to it as they are written, not into one String.
    spill: Option<&'a mut super::spill::Spill>,
}

impl<'a> Frame<'a> {
    /// Move the report text to this spool whenever a chunk of it is written.
    pub(crate) fn set_spill(&mut self, spill: Option<&'a mut super::spill::Spill>) {
        self.spill = spill;
    }

    pub(crate) fn new(registry: &'a Registry, expected: &'a [Input]) -> Self {
        let mut requests = BTreeMap::<_, Vec<Expected<'_>>>::new();
        for input in expected {
            let slot = requests.entry(instance(input)).or_default();
            if !slot.iter().any(|request| request.input == input) {
                slot.push(Expected {
                    input,
                    matched: false,
                });
            }
        }
        Self {
            registry,
            expected: requests,
            observed: BTreeMap::new(),
            covered: BTreeMap::new(),
            absent_stops: BTreeMap::new(),
            faulted_rows: BTreeSet::new(),
            counts: BTreeMap::new(),
            attempts: 0,
            batches: 0,
            spill: None,
        }
    }

    pub(crate) fn batch(
        &mut self,
        source: &str,
        batch: &WitnessBatch,
        translation: impl Fn(&Input) -> Option<TranslationUse>,
        text: &mut String,
    ) {
        let batch_id = self.batches;
        self.batches += 1;
        self.attempts += batch.replay_attempts().count();
        for (witness, evaluation, input) in batch.events() {
            let key = input.row;
            let binding = self
                .registry
                .branches
                .get(&(key, witness.branch()))
                .into_iter()
                .flatten()
                .map(|&index| (index, &self.registry.rows[&key].1[index]))
                .filter(|(_, entry)| admit_binding(witness, entry).is_ok());
            let mut observed = false;
            let mut prescribed = false;
            if let Run::Replay { capture } = input.run
                && provenance_valid(input)
            {
                let event = Evidence {
                    witness,
                    sequence: evaluation,
                    input,
                };
                let mode = AuditMode::Replay {
                    capture,
                    expected: &[],
                };
                for (index, entry) in binding {
                    observed = true;
                    match admit(&event, entry, mode, None, &[]) {
                        Ok(()) => {
                            self.covered.entry(key).or_default().insert(index);
                            prescribed = true;
                        }
                        Err(super::Missing::UnprovedAbsence) => {
                            self.absent_stops.entry(key).or_default().insert(index);
                        }
                        Err(_) => {}
                    }
                }
            }
            if observed {
                let actual = self.observed.entry(key).or_default();
                actual.count += 1;
                actual.kinds.insert(input.provenance.kind().code());
                if prescribed && let Some(requests) = self.expected.get_mut(&instance(input)) {
                    for request in requests.iter_mut().filter(|request| request.input == input) {
                        request.matched = true;
                    }
                }
            } else {
                self.faulted_rows.insert(key);
            }
            let disposition = match (observed, prescribed) {
                (true, true) => "prescribed",
                (true, false) => "observed",
                _ => "rejected",
            };
            *self.counts.entry(disposition).or_default() += 1;
            let (file, line, column) = witness.site();
            let _ = write!(
                text,
                "seal_event={disposition} provider={source} batch={batch_id} evaluation={evaluation} row={} run={:?} occurrence={:?} scenario={} class={} kind={} offer={:#x} specialization={:?} provenance={:?} predicate={} branch={} outcome={:?} consumer={} site={file}:{line}:{column}",
                display_key(key),
                input.run,
                input.occurrence,
                input.scenario,
                input.class,
                input.provenance.kind().code(),
                input.device_offer,
                input.specialization,
                input.provenance,
                witness.predicate(),
                witness.branch(),
                witness.outcome(),
                witness.consumption()
            );
            if let Some(translation) = translation(input) {
                let _ = write!(
                    text,
                    " adoption_command={:?} stage={:?} program={:016x} translation_specialization={:016x} result={:016x?}",
                    translation.command,
                    translation.stage,
                    translation.program,
                    translation.specialization,
                    translation.result
                );
            }
            text.push('\n');
            if let Some(spill) = &mut self.spill {
                spill.drain_if_full(text);
            }
        }
    }

    pub(crate) fn finding(
        &mut self,
        source: &str,
        row: Option<RowKey<'static>>,
        command: u64,
        reason: &'static str,
        detail: impl std::fmt::Display,
        text: &mut String,
    ) {
        *self.counts.entry(reason).or_default() += 1;
        let _ = write!(
            text,
            "seal_runtime_gap={reason} provider={source} command={command}"
        );
        if let Some(row) = row {
            self.faulted_rows.insert(row);
            let _ = write!(text, " row={}", display_key(row));
        }
        let _ = writeln!(text, " {detail}");
    }

    pub(crate) fn finish(mut self, proofs: &Proofs<'_>, text: &mut String) {
        let mut families = BTreeMap::<_, Count>::new();
        let mut classes_expected = 0;
        let mut classes_missing = 0;
        let mut branches_expected = 0;
        let mut branches_missing = 0;
        let mut kinds_unregistered = 0;
        let mut ledger_expected = 0;
        let mut ledger_matched = 0;
        let mut ledger_absent = BTreeMap::<_, BTreeSet<_>>::new();
        let mut ledger_absent_count = 0;
        for request in self.expected.values().flatten() {
            ledger_expected += 1;
            let input = request.input;
            let key = input.row;
            let source = provider(key, input.provenance.kind());
            let status = if request.matched {
                ledger_matched += 1;
                "witnessed"
            } else if let Some((proof, branches)) = self.absence(proofs, input) {
                ledger_absent.entry(key).or_default().extend(branches);
                ledger_absent_count += 1;
                let _ = writeln!(
                    text,
                    "seal_absent row={} operand={:?} bytes={:?} consumer={:?} writer={:?} expected_writer={:?} searched={:?} proof={}",
                    display_key(key),
                    proof.operand,
                    proof.bytes,
                    proof.consumer,
                    proof.writer,
                    proof.expected_writer,
                    proof.searched,
                    proof.reference
                );
                "absent"
            } else {
                self.faulted_rows.insert(key);
                "gap"
            };
            let _ = writeln!(
                text,
                "seal_runtime_instance={status} provider={source} row={} run={:?} occurrence={:?} scenario={} class={} kind={} offer={:#x} specialization={:?} provenance={:?}",
                display_key(key),
                input.run,
                input.occurrence,
                input.scenario,
                input.class,
                input.provenance.kind().code(),
                input.device_offer,
                input.specialization,
                input.provenance
            );
        }
        for (&key, (row, entries)) in &self.registry.rows {
            let count = families.entry(key.family).or_default();
            count.rows += 1;
            let observed = self.observed.get(&key);
            let observed_count = observed.map_or(0, |actual| actual.count);
            let faulted = self.faulted_rows.contains(&key);
            if row.retired && entries.is_empty() && observed_count == 0 && !faulted {
                count.retired += 1;
                let _ = writeln!(
                    text,
                    "seal_row=RETIRED row={} source={:?}",
                    display_key(key),
                    row.source
                );
                continue;
            }
            if entries.is_empty()
                && observed_count == 0
                && !faulted
                && let Some(proof) = proofs.live_only.iter().find(|proof| {
                    proof.row == key
                        && catalogues::known_boundary(proof.boundary)
                        && nonempty(proof.reason)
                        && nonempty(proof.reference)
                })
            {
                count.live_only += 1;
                let _ = writeln!(
                    text,
                    "seal_row=LIVE-ONLY row={} boundary={:?} reason={:?} proof={}",
                    display_key(key),
                    proof.boundary,
                    proof.reason,
                    proof.reference
                );
                continue;
            }
            let covered = self.covered.get(&key);
            let mut open = false;
            // fixm4gap: the one registered branch a LIVE-ONLY proof names is never witnessed by it; the row is counted LIVE-ONLY.
            let live_only_branch = super::live_only_branch_of(proofs, key, entries);
            let mut live_only_open = 0;
            let mut kinds = BTreeSet::new();
            let mut classes = BTreeSet::new();
            let mut missing_classes = BTreeSet::new();
            for (index, entry) in entries.iter().enumerate() {
                kinds.insert(entry.kind.code());
                let class = (entry.scenario, entry.kind, entry.class);
                classes.insert(class);
                branches_expected += 1;
                let unwitnessed = !covered.is_some_and(|covered| covered.contains(&index))
                    && !ledger_absent.get(&key).is_some_and(|absent| absent.contains(&index));
                if unwitnessed && live_only_branch.is_some_and(|proof| proof.branch == entry.binding.branch) {
                    live_only_open += 1;
                } else if unwitnessed {
                    open = true;
                    branches_missing += 1;
                    missing_classes.insert(class);
                    let _ = writeln!(
                        text,
                        "seal_gap row={} provider={} prescribed={} actual={:?} scenario={} class={} branch={} outcome={:?} proof={}",
                        display_key(key),
                        provider(key, entry.kind),
                        entry.kind.code(),
                        observed.map(|actual| &actual.kinds),
                        entry.scenario,
                        entry.class,
                        entry.binding.branch,
                        entry.binding.outcome,
                        entry.proof
                    );
                }
            }
            classes_expected += classes.len();
            classes_missing += missing_classes.len();
            for kind in row.kinds.split('/').filter(|kind| !kinds.contains(kind)) {
                if let Some(retired) = InputKind::parse(kind).and_then(|parsed| super::retired::kind_retired(key, parsed))
                    && !observed.is_some_and(|actual| actual.kinds.contains(kind))
                {
                    let _ = writeln!(text, "seal_kind=RETIRED row={} kind={kind} reason={:?} retired_by={:?}",
                        display_key(key), retired.reason, retired.retired_by);
                    continue;
                }
                open = true;
                kinds_unregistered += 1;
                let source =
                    InputKind::parse(kind).map_or("unregistered", |kind| provider(key, kind));
                let _ = writeln!(
                    text,
                    "seal_gap row={} provider={source} prescribed={kind} reason=missing_class_branch_registration source={:?}",
                    display_key(key),
                    row.source
                );
            }
            let outcomes: BTreeSet<_> = entries.iter().map(|entry| entry.binding.outcome).collect();
            let direction = match (outcomes.len(), outcomes.first()) {
                (1, Some(ExpectedOutcome::Pass)) => Some(Direction::PassesForAll),
                (1, Some(ExpectedOutcome::Fail)) => Some(Direction::FailsForAll),
                _ => None,
            };
            let status = if faulted || open || row.retired {
                count.gaps += 1;
                "gap"
            } else if live_only_open != 0 && let Some(proof) = live_only_branch {
                count.live_only += 1;
                let _ = writeln!(text, "seal_branch=LIVE-ONLY row={} branch={} unwitnessed={live_only_open} boundary={:?} reason={:?} proof={}",
                    display_key(key), proof.branch, proof.boundary, proof.reason, proof.reference);
                "LIVE-ONLY"
            } else if ledger_absent.contains_key(&key) {
                count.residual += 1;
                "absent"
            } else if let Some(direction) = direction {
                let entries: Vec<_> = entries.iter().collect();
                if proofs
                    .domains
                    .iter()
                    .any(|proof| proof.row == key && valid_domain(proof, &entries, direction))
                {
                    count.one_sided += 1;
                    "one-sided"
                } else {
                    count.gaps += 1;
                    let _ = writeln!(
                        text,
                        "seal_gap row={} reason=one_sided_domain_unproved direction={direction:?}",
                        display_key(key)
                    );
                    "gap"
                }
            } else {
                count.witnessed += 1;
                "witnessed"
            };
            let _ = writeln!(
                text,
                "seal_row={status} row={} replay_observed={observed_count}",
                display_key(key)
            );
        }
        text.push_str(
            "family | rows | witnessed | one-sided | absent | LIVE-ONLY | RETIRED | gaps\n",
        );
        let mut total = Count::default();
        for (family, count) in families {
            append_count(text, family, &count);
            total.add(&count);
        }
        append_count(text, "TOTAL", &total);
        let _ = writeln!(
            text,
            "seal_replay_obligations classes_expected={classes_expected} classes_missing={classes_missing} branches_expected={branches_expected} branches_missing={branches_missing} kinds_unregistered={kinds_unregistered}"
        );
        let _ = writeln!(
            text,
            "seal_replay_instances range_ledger_expected={ledger_expected} range_ledger_witnessed={ledger_matched} range_ledger_absent={ledger_absent_count} range_ledger_gaps={} attempts={} prescribed={} observed={} rejected={} lookup_marker_missing={} writer_ambiguous={} lowering_receipts_absent={}",
            ledger_expected - ledger_matched - ledger_absent_count,
            self.attempts,
            self.count("prescribed"),
            self.count("observed"),
            self.count("rejected"),
            self.count("lookup_marker_missing"),
            self.count("writer_ambiguous"),
            self.count("lowering_receipts_absent")
        );
    }

    fn count(&self, name: &str) -> usize {
        self.counts.get(name).copied().unwrap_or(0)
    }

    fn absence<'p>(
        &self,
        proofs: &'p Proofs<'p>,
        input: &Input,
    ) -> Option<(&'p super::AbsentInputProof<'p>, Vec<usize>)> {
        let Run::Replay { capture } = input.run else {
            return None;
        };
        let (_, entries) = self.registry.rows.get(&input.row)?;
        let mode = AuditMode::Replay {
            capture,
            expected: &[],
        };
        proofs.absent.iter().find_map(|proof| {
            let branches: Vec<_> = entries
                .iter()
                .enumerate()
                .filter_map(|(index, entry)| {
                    let Provenance::Absent { operand, .. } = input.provenance else { return None };
                    ((entry.scenario, entry.class, entry.kind)
                        == (input.scenario, input.class, input.provenance.kind())
                        && self.absent_stops.get(&input.row).is_some_and(|stops| stops.contains(&index))
                        && valid_absence(proof, mode, entry, input, operand))
                    .then_some(index)
                })
                .collect();
            (!branches.is_empty()).then_some((proof, branches))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rdna::seal::{Evaluation, On, Provenance};

    #[test]
    fn fixm2c_runtime_instance_keeps_its_command_and_resource_generation() {
        let entries = registry::parse(
            "example",
            include_str!("../gpu/native_frame/issue/allwhy/catalogue/example.seal.tsv"),
        )
        .unwrap();
        let key = entries[0].row;
        let registry = Registry::new(
            [Row {
                key,
                kinds: "E",
                source: entries[0].source,
                retired: false,
            }],
            entries.into_iter().filter(|entry| entry.row == key),
        )
        .unwrap();
        let input = |command, class| Input {
            row: key,
            scenario: "observed",
            class,
            occurrence: Occurrence {
                command,
                version: 7,
                generation: 4,
            },
            run: Run::Replay { capture: 12 },
            device_offer: 0,
            specialization: "checked integer",
            provenance: Provenance::Exact {
                facts: "ordered synthetic command operand",
            },
        };
        let requests = [input(40, "small"), input(41, "small"), input(42, "large")];
        let mut batch = WitnessBatch::default();
        let mut wrong = requests[1].clone();
        wrong.occurrence.generation += 1;
        for (operand, value) in [
            (requests[0].clone(), 1),
            (wrong, 0),
            (requests[2].clone(), 8),
        ] {
            let mut evaluation = Evaluation::<On>::begin(&mut batch, || operand);
            let _ = rdna::seal_example::checked_entry(&mut evaluation, value);
        }
        let mut fixture = requests[1].clone();
        fixture.run = Run::Fixture;
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || fixture);
        let _ = rdna::seal_example::checked_entry(&mut evaluation, 2);
        drop(evaluation);

        let mut report = String::new();
        let mut frame = Frame::new(&registry, &requests);
        frame.batch("synthetic_commands", &batch, |_| None, &mut report);
        frame.finish(&Proofs::default(), &mut report);
        assert!(report.contains("range_ledger_expected=3 range_ledger_witnessed=2 range_ledger_absent=0 range_ledger_gaps=1"), "{report}");
        assert!(
            report
                .lines()
                .any(|line| line.starts_with("seal_runtime_instance=gap")
                    && line.contains("command: 41, version: 7, generation: 4"))
        );
        assert!(report.lines().any(|line| line.starts_with("seal_event=rejected") && line.contains("run=Fixture")));
        assert!(report.contains("example | 1 | 0 | 0 | 0 | 0 | 0 | 1"));
        assert!(report.contains("TOTAL | 1 | 0 | 0 | 0 | 0 | 0 | 1"));
        assert!(report.contains(
            "classes_expected=2 classes_missing=0 branches_expected=2 branches_missing=0"
        ));
    }
}
