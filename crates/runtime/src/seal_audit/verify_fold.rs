//! The catalogue audit as a running fold (fixm4mem3). Each batch's events go
//! through `admit` once, in order, into state bounded by the catalogue and the
//! expected instances: per (row, obligation, instance) whether it was committed
//! and the nearest rejected event's description, per row whether it saw an event,
//! and the earlier-stop inputs a domain proof names. No event or input is kept,
//! so a replay frame can drop each command's evidence at its end. `verify` is this
//! fold fed every batch at once: one audit, one verdict code.

use super::*;

struct Slot {
    /// Index into `VerifyFold::expected`, or the unit audit's one unbound instance.
    instance: Option<usize>,
    committed: bool,
    /// A sealed stop over a proved absent operand closed this obligation.
    absent_closed: bool,
    /// The strongest rejection so far: its reason and the event as the gap line names it.
    nearest: Option<(Missing, String)>,
}

pub(crate) struct VerifyFold<'a> {
    by_row: BTreeMap<RowKey<'a>, (Row<'a>, Vec<&'a Entry<'a>>)>,
    entries: &'a [Entry<'a>],
    replay: Option<u64>,
    expected: Vec<Input>,
    proofs: Proofs<'a>,
    slots: BTreeMap<(RowKey<'a>, usize), Vec<Slot>>,
    seen: BTreeSet<RowKey<'a>>,
    /// The branches each row's events have named (fixm4gap: a branch proved unreachable must have no witness).
    branches_seen: BTreeSet<(RowKey<'a>, &'static str)>,
    /// The input kinds each row's events have carried (fixm4gap: a retired kind must have none).
    kinds_seen: BTreeSet<(RowKey<'a>, InputKind)>,
    /// Rows whose every event so far is a command-free device report.
    device_only: BTreeMap<RowKey<'a>, bool>,
    /// (domain proof, stop input) pairs witnessed failing at the proof's earlier stop.
    stop_hits: BTreeSet<(usize, usize)>,
    /// The catalogue error the held audit names after an unregistered recording gap.
    crosswalk_error: Option<String>,
    /// The first event of an unregistered row (held audit: before any row verdict).
    evidence_error: Option<String>,
    events: usize,
}

impl<'a> VerifyFold<'a> {
    pub(crate) fn new(
        rows: impl IntoIterator<Item = Row<'a>>,
        entries: &'a [Entry<'a>],
        mode: AuditMode<'_>,
        proofs: &Proofs<'a>,
    ) -> Result<Self, String> {
        let mut by_row: BTreeMap<_, (Row<'a>, Vec<_>)> = BTreeMap::new();
        for row in rows {
            if by_row.insert(row.key, (row, Vec::new())).is_some() {
                return Err(format!("duplicate catalogue key {}", display_key(row.key)));
            }
        }
        if by_row.is_empty() {
            return Err("seal audit has no catalogue rows".into());
        }
        let mut crosswalk_error = None;
        for entry in entries {
            match by_row.get_mut(&entry.row) {
                Some((_, requirements)) => requirements.push(entry),
                None => {
                    crosswalk_error = Some(format!("seal crosswalk key missing from catalogue: {}", display_key(entry.row)));
                    break;
                }
            }
        }
        let replay = match mode {
            AuditMode::Unit { .. } => None,
            AuditMode::Replay { capture, .. } => Some(capture),
        };
        let mut fold = Self {
            by_row, entries, replay, expected: Vec::new(), proofs: *proofs, slots: BTreeMap::new(),
            seen: BTreeSet::new(), branches_seen: BTreeSet::new(), kinds_seen: BTreeSet::new(), device_only: BTreeMap::new(), stop_hits: BTreeSet::new(),
            crosswalk_error, evidence_error: None, events: 0,
        };
        if fold.crosswalk_error.is_none() {
            for (&key, (_, requirements)) in &fold.by_row {
                for index in 0..requirements.len() {
                    fold.slots.insert((key, index), Vec::new());
                }
            }
            fold.expect(mode.expected().iter().cloned());
            if fold.replay.is_none() {
                // The unit audit binds an obligation with no expected instance to any committed event.
                for (&key, (_, requirements)) in &fold.by_row {
                    for (index, want) in requirements.iter().enumerate() {
                        let slots = fold.slots.get_mut(&(key, index)).expect("slot per obligation");
                        if slots.is_empty() && want.kind != InputKind::Tainted {
                            slots.push(Slot { instance: None, committed: false, absent_closed: false, nearest: None });
                        }
                    }
                }
            }
        }
        Ok(fold)
    }

    fn mode(&self) -> AuditMode<'_> {
        match self.replay {
            None => AuditMode::Unit { expected: &self.expected },
            Some(capture) => AuditMode::Replay { capture, expected: &self.expected },
        }
    }

    /// Expected instances (the replay ledger). Each must arrive before the events that answer it: the
    /// native producer records its ledger instance before it begins that evaluation.
    pub(crate) fn expect(&mut self, inputs: impl IntoIterator<Item = Input>) {
        for input in inputs {
            let index = self.expected.len();
            if self.crosswalk_error.is_none() && let Some((_, requirements)) = self.by_row.get(&input.row) {
                for (want_index, want) in requirements.iter().enumerate() {
                    if input.scenario == want.scenario && input.class == want.class && input.provenance.kind() == want.kind {
                        self.slots.get_mut(&(input.row, want_index)).expect("slot per obligation")
                            .push(Slot { instance: Some(index), committed: false, absent_closed: false, nearest: None });
                    }
                }
            }
            self.expected.push(input);
        }
    }

    pub(crate) fn batch(&mut self, batch: &WitnessBatch) {
        if self.crosswalk_error.is_some() || self.evidence_error.is_some() {
            return;
        }
        for (witness, sequence, input) in batch.events() {
            self.events += 1;
            let Some((_, requirements)) = self.by_row.get(&input.row) else {
                if self.replay.is_some()
                    && catalogues::FAMILIES.contains(&input.row.family)
                    && self.by_row.values().all(|(row, _)| row.key.family != input.row.family)
                {
                    continue;
                }
                self.evidence_error = Some(format!("unregistered evidence row: {}", display_key(input.row)));
                return;
            };
            let key = self.by_row.get_key_value(&input.row).map(|(key, _)| *key).expect("row above");
            self.seen.insert(key);
            self.branches_seen.insert((key, witness.branch()));
            self.kinds_seen.insert((key, input.provenance.kind()));
            let device = input.occurrence.command == crate::gpu::native_frame::issue::seam::Unrun::NO_CMD
                && input.provenance.kind() == InputKind::Device;
            *self.device_only.entry(key).or_insert(true) &= device;
            let event = Evidence { witness, sequence, input };
            let mode = match self.replay {
                None => AuditMode::Unit { expected: &self.expected },
                Some(capture) => AuditMode::Replay { capture, expected: &self.expected },
            };
            for (want_index, want) in requirements.iter().enumerate() {
                let Some(slots) = self.slots.get_mut(&(key, want_index)) else { continue };
                for slot in slots.iter_mut().filter(|slot| !slot.committed) {
                    let instance = slot.instance.map(|index| &self.expected[index]);
                    match admit(&event, want, mode, instance, self.proofs.absent) {
                        Ok(()) => {
                            slot.committed = true;
                            slot.absent_closed = matches!(input.provenance, Provenance::Absent { .. });
                        }
                        Err(reason) => {
                            if slot.nearest.as_ref().is_none_or(|(prior, _)| reason > *prior) {
                                slot.nearest = Some((reason, describe(&event)));
                            }
                        }
                    }
                }
            }
            for (proof_index, proof) in self.proofs.domains.iter().enumerate() {
                let Some(earlier) = proof.earlier_stop else { continue };
                if witness.branch() != earlier || witness.outcome() != Outcome::Fail {
                    continue;
                }
                for (stop_index, stop) in proof.stop_inputs.iter().enumerate() {
                    if stop == input {
                        self.stop_hits.insert((proof_index, stop_index));
                    }
                }
            }
        }
    }

    /// Events taken so far.
    pub(crate) fn events(&self) -> usize {
        self.events
    }

    pub(crate) fn finish(mut self, mut recording_gaps: BTreeMap<RowKey<'a>, Vec<String>>) -> Result<Audit, String> {
        if let Some(row) = recording_gaps.keys().find(|row| !self.by_row.contains_key(*row)) {
            return Err(format!("unregistered recording gap: {}", display_key(*row)));
        }
        if let Some(error) = self.crosswalk_error.take().or_else(|| self.evidence_error.take()) {
            return Err(error);
        }
        let proofs = self.proofs;
        let mode = self.mode();
        let batch_rows: BTreeSet<_> = proofs.domains.iter().filter_map(|proof| match proof.direction {
            Direction::DeviceReportsAtBatch { batch } => Some(batch),
            _ => None,
        }).collect();
        let mut batch_witnesses = BTreeSet::new();
        let mut batch_scoped = Vec::new();
        let mut audit = Audit {
            families: BTreeMap::new(),
            gaps: Vec::new(),
            retired: Vec::new(),
            live_only_branches: Vec::new(),
            proved_branches: Vec::new(),
            expected_branches: 0,
            missing_branches: 0,
            expected_classes: 0,
            missing_classes: 0,
            unregistered_kinds: 0,
        };
        for (&key, (row, requirements)) in &self.by_row {
            let row = *row;
            let count = audit.families.entry(key.family.into()).or_default();
            count.rows += 1;
            let has_events = self.seen.contains(&key);
            if row.retired {
                let mut matches = proofs.retired.iter().filter(|proof| proof.row == key);
                if let Some(proof) = matches.next().filter(|proof| valid_retirement(proof))
                    && matches.next().is_none() && requirements.is_empty() && !has_events
                {
                    count.retired += 1;
                    audit.retired.push(format!(
                        "RETIRED {} | replacements={} | test={}",
                        display_key(key), proof.replacements.join(", "), proof.test,
                    ));
                } else {
                    count.gaps += 1;
                    audit.gaps.push(format!("{} | invalid retirement proof or remaining witness credit", display_key(key)));
                }
                continue;
            }
            let mut domain_proofs = proofs.domains.iter().enumerate().filter(|(_, proof)| proof.row == key);
            let domain = domain_proofs.next();
            if let Some((_, proof)) = domain
                && let Direction::DeviceReportsAtBatch { batch } = proof.direction
                && domain_proofs.next().is_none()
                && row.kinds == "G"
                && requirements.is_empty()
                && !has_events
                && mode.expected().iter().all(|input| input.row != key)
                && proof.classes.is_empty()
                && proof.source == row.source
                && nonempty(proof.premises)
                && nonempty(proof.exclusion)
                && nonempty(proof.test)
                && (proof.executable)(proof.classes, proof.premises)
            {
                batch_scoped.push((key, batch, proof.predicate, proof.branch, proof.test));
                continue;
            }
            let row_kinds: BTreeSet<_> = row
                .kinds
                .split('/')
                .map(|kind| {
                    InputKind::parse(kind)
                        .ok_or_else(|| format!("{} | invalid prescribed kind {kind}", display_key(key)))
                })
                .collect::<Result<_, _>>()?;
            let registered_kinds: BTreeSet<_> = requirements.iter().map(|row| row.kind).collect();
            if !registered_kinds.is_subset(&row_kinds) {
                return Err(format!(
                    "{} | crosswalk uses kinds outside the catalogue prescription",
                    display_key(key)
                ));
            }
            let mut row_gaps = Vec::new();
            let mut absent_closed = Vec::new();
            // fixm4gap: one registered branch a live-only proof names. It is never witnessed by the proof: an
            // unwitnessed instance of it is set aside here and the row is counted LIVE-ONLY, never witnessed.
            let live_only_proofs: Vec<_> = proofs.live_only_branches.iter().filter(|proof| proof.row == key).collect();
            let live_only_branch = match live_only_proofs.as_slice() {
                [] => None,
                [proof] if valid_live_only_branch(proof, requirements.iter().map(|want| want.binding.branch)) => Some(*proof),
                _ => {
                    row_gaps.push(format!("{} | invalid LIVE-ONLY branch proof: one registered branch with a known boundary, reason and reference",
                        display_key(key)));
                    None
                }
            };
            let mut live_only_open = 0;
            let mut classes = BTreeSet::new();
            let mut missing_classes = BTreeSet::new();
            for (want_index, want) in requirements.iter().enumerate() {
                let class = (want.scenario, want.kind, want.class);
                classes.insert(class);
                // A branch proved unreachable over the legal domain owes no witness, and must not have one.
                if !self.branches_seen.iter().any(|(row, branch)| *row == key && *branch == want.binding.branch)
                    && proofs.branches.iter().any(|proof| valid_branch_proof(proof, requirements, want))
                {
                    audit.proved_branches.push(format!("BRANCH-PROOF {} | branch={} | test={}",
                        display_key(key), want.binding.branch, want.proof));
                    continue;
                }
                let slots = &self.slots[&(key, want_index)];
                audit.expected_branches += slots.len().max(1);
                let live_only = live_only_branch.is_some_and(|proof| proof.branch == want.binding.branch);
                if slots.is_empty() {
                    if live_only {
                        live_only_open += 1;
                    } else {
                        audit.missing_branches += 1;
                        missing_classes.insert(class);
                        missing_evidence(&mut row_gaps, want, None, None);
                    }
                }
                for slot in slots {
                    if slot.committed {
                        if slot.absent_closed {
                            absent_closed.push(*want);
                        }
                        continue;
                    }
                    if live_only {
                        live_only_open += 1;
                        continue;
                    }
                    audit.missing_branches += 1;
                    missing_classes.insert(class);
                    missing_evidence(
                        &mut row_gaps,
                        want,
                        slot.instance.map(|index| self.expected[index].occurrence),
                        slot.nearest.as_ref().map(|(reason, actual)| (*reason, actual.as_str())),
                    );
                }
            }
            audit.expected_classes += classes.len();
            audit.missing_classes += missing_classes.len();
            let mut unregistered: Vec<_> = row_kinds.difference(&registered_kinds).copied().collect();
            // fixm4gap: a kind retired in `retired.tsv` is not registered and has no witness; its test must pass.
            for proof in proofs.retired_kinds.iter().filter(|proof| proof.row == key) {
                let kind_events = self.kinds_seen.contains(&(key, proof.kind));
                if unregistered.contains(&proof.kind) && !kind_events && row_kinds.contains(&proof.kind)
                    && nonempty(proof.reason) && nonempty(proof.retired_by) && nonempty(proof.test) && (proof.executable)()
                {
                    unregistered.retain(|kind| *kind != proof.kind);
                    audit.retired.push(format!(
                        "RETIRED-KIND {} | kind={} | reason={} | retired_by={} | test={}",
                        display_key(key), proof.kind.code(), proof.reason, proof.retired_by, proof.test,
                    ));
                } else {
                    row_gaps.push(format!(
                        "{} | invalid kind retirement {}: the kind is registered, witnessed, not prescribed, or its test fails",
                        display_key(key), proof.kind.code(),
                    ));
                }
            }
            audit.unregistered_kinds += unregistered.len();
            for kind in &unregistered {
                row_gaps.push(format!(
                    "{} | prescribed={} actual=none | missing class/branch registration | source={}",
                    display_key(key),
                    kind.code(),
                    row.source
                ));
            }

            let outcomes: BTreeSet<_> = requirements.iter().map(|row| row.binding.outcome).collect();
            let direction = match (outcomes.len(), outcomes.first()) {
                (1, Some(ExpectedOutcome::Pass)) => Some(Direction::PassesForAll),
                (1, Some(ExpectedOutcome::Fail)) => Some(Direction::FailsForAll),
                _ => None,
            };
            let inaccessible = domain.is_some_and(|(proof_index, proof)| {
                requirements.is_empty()
                    && proof.direction == Direction::UpstreamInaccessible
                    && proof.classes.is_empty()
                    && nonempty(proof.premises)
                    && nonempty(proof.exclusion)
                    && nonempty(proof.test)
                    && proof.source == row.source
                    && (proof.executable)(proof.classes, proof.premises)
                    && proof.earlier_stop.is_some() && {
                        let mut suppressed = mode
                            .expected()
                            .iter()
                            .filter(|input| input.row == key)
                            .peekable();
                        suppressed.peek().is_some()
                            && suppressed.all(|target| {
                                proof.stop_inputs.iter().enumerate().any(|(stop_index, stop)| {
                                    stop.run == target.run
                                        && stop.run == mode.run()
                                        && stop.occurrence == target.occurrence
                                        && stop.device_offer == target.device_offer
                                        && stop.specialization == target.specialization
                                        && self.stop_hits.contains(&(proof_index, stop_index))
                                })
                            })
                    }
            });
            let domain = domain.map(|(_, proof)| proof);
            if let Some(gaps) = recording_gaps.remove(&key).filter(|gaps| !gaps.is_empty()) {
                count.gaps += 1;
                audit.gaps.extend(row_gaps);
                audit.gaps.extend(gaps.into_iter().map(|gap| format!("{} | {gap}", display_key(key))));
            } else if inaccessible {
                count.one_sided += 1;
            } else if row_gaps.is_empty() && live_only_open != 0 && let Some(proof) = live_only_branch {
                count.live_only += 1;
                audit.live_only_branches.push(format!(
                    "LIVE-ONLY-BRANCH {} | branch={} | unwitnessed instances={live_only_open} | boundary={}::{} | reason={} | proof={}",
                    display_key(key), proof.branch, proof.boundary.file, proof.boundary.function, proof.reason, proof.reference,
                ));
            } else if row_gaps.is_empty() && !absent_closed.is_empty() {
                let unpaired: Vec<_> = absent_closed.iter().filter(|want| {
                    !self.entries.iter().any(|other| other.binding.predicate == want.binding.predicate
                        && other.binding.outcome == ExpectedOutcome::Pass)
                }).map(|want| want.binding.predicate).collect();
                if unpaired.is_empty() {
                    count.residual += 1;
                } else {
                    count.gaps += 1;
                    audit.gaps.push(format!(
                        "{} | absent input stop has no registered present witness: {}",
                        display_key(key), unpaired.join(", "),
                    ));
                }
            } else if row_gaps.is_empty() {
                if let Some(direction) = direction {
                    if domain.is_some_and(|proof| valid_domain(proof, requirements, direction)) {
                        count.one_sided += 1;
                    } else {
                        count.gaps += 1;
                        audit.gaps.push(format!(
                            "{} | missing one-sided domain proof {direction:?} | source={}",
                            display_key(key),
                            row.source
                        ));
                    }
                } else {
                    count.witnessed += 1;
                    if batch_rows.contains(&key)
                        && row.kinds == "G"
                        && self.device_only.get(&key).copied().unwrap_or(true)
                    {
                        for failure in requirements.iter().filter(|entry| entry.binding.outcome == ExpectedOutcome::Fail) {
                            let predicate = failure.binding.predicate;
                            if requirements.iter().any(|entry| {
                                entry.binding.predicate == predicate && entry.binding.outcome == ExpectedOutcome::Pass
                            }) {
                                batch_witnesses.insert((key, predicate, failure.binding.branch));
                            }
                        }
                    }
                }
            } else if requirements.is_empty()
                && proofs.live_only.iter().any(|proof| {
                    proof.row == key
                        && catalogues::known_boundary(proof.boundary)
                        && nonempty(proof.boundary.function)
                        && nonempty(proof.reason)
                        && nonempty(proof.reference)
                })
            {
                count.live_only += 1;
            } else {
                count.gaps += 1;
                audit.gaps.extend(row_gaps);
            }
        }
        for (key, batch, predicate, branch, test) in batch_scoped {
            let count = audit.families.get_mut(key.family).expect("counted command row");
            if batch_witnesses.contains(&(batch, predicate, branch)) {
                count.one_sided += 1;
            } else {
                count.gaps += 1;
                audit.gaps.push(format!(
                    "{} | prescribed=G | missing paired batch evidence: {} | predicate={predicate} | proof={test}",
                    display_key(key), display_key(batch),
                ));
            }
        }
        Ok(audit)
    }
}

/// The rejected event as a gap line names it.
fn describe(event: &Evidence<'_>) -> String {
    let (file, line, column) = event.witness.site();
    format!(
        "{} {} {:?} eval={} {file}:{line}:{column}",
        event.input.provenance.kind().code(),
        event.witness.branch(),
        event.witness.outcome(),
        event.sequence
    )
}
