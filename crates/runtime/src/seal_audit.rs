//! The shared join126 audit. Catalogue obligations are loaded before fixture or replay
//! events enter the matcher. Only the sealed batch is a source of positive evidence.
#![allow(dead_code)] // Family drivers move here in the join fix wave.

use rdna::seal::registry::{Entry, ExpectedOutcome};
use rdna::seal::{
    DecisiveWitness, Input, InputKind, Occurrence, Outcome, Provenance, RowKey, Run, WitnessBatch,
    WriterInput,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::{self, Write};

pub(crate) mod catalogues;
pub(crate) mod renames;
pub(crate) mod replay;
pub(crate) mod retired;
pub(crate) mod spill;
pub(crate) mod translation_replay;
#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Row<'a> {
    pub key: RowKey<'a>,
    pub kinds: &'a str,
    pub source: &'a str,
    pub retired: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Direction {
    PassesForAll,
    FailsForAll,
    UpstreamInaccessible,
    /// The command has no device status. The referenced batch predicate does.
    DeviceReportsAtBatch { batch: RowKey<'static> },
}

/// The registered domain supplies the denominator. A proof must name the executable
/// test that establishes exhaustiveness, feasibility and preserved correlations.
pub(crate) struct DomainProof<'a> {
    pub row: RowKey<'a>,
    pub direction: Direction,
    pub predicate: &'a str,
    pub branch: &'a str,
    pub source: &'a str,
    pub premises: &'a str,
    pub classes: &'a [(&'a str, &'a str)],
    pub exclusion: &'a str,
    pub test: &'a str,
    pub executable: fn(classes: &[(&str, &str)], premises: &str) -> bool,
    /// A committed earlier stopping branch for an upstream-inaccessible row.
    pub earlier_stop: Option<&'a str>,
    pub stop_inputs: &'a [Input],
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) enum SearchSource {
    CommandCapture,
    HostMappings,
    RunAllWriterVersions,
    StagingAliasPlaneLifetimes,
    GpuResources,
    PriorLegalNativeProbe,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum SearchResult<'a> {
    Absent(&'a str),
    Present(&'a str),
    Inconclusive(&'a str),
}

/// Closes one missing-input obligation of one occurrence. The production stop
/// arm must have committed a sealed failure whose input carries
/// `Provenance::Absent` for this operand. The proof itself never stands in for
/// that event: it only names the absent operand and what was searched.
pub(crate) struct AbsentInputProof<'a> {
    pub row: RowKey<'a>,
    pub run: Run,
    pub operand: &'a str,
    /// Guest bytes of the absent operand. An unreached native result has none.
    pub bytes: Option<std::ops::Range<u64>>,
    pub consumer: Occurrence,
    /// The writer occurrence that would have produced it. An unreached native
    /// operation of the consumer's own command has no earlier writer.
    pub writer: Option<Occurrence>,
    pub expected_writer: &'a str,
    pub searched: &'a [(SearchSource, SearchResult<'a>)],
    pub reference: &'a str,
}

/// One branch of a mixed row closed as unreachable. A `DomainProof` is per row; a row whose other branches are witnessed closes one
/// branch only by a named proof test that walks the whole legal domain through the production builders and fails if any input reaches
/// the branch. The test is named by the function itself (`branch_proof_test!`); the audit runs the walk the test runs and rejects a
/// declared name that is not the function's own, an empty premise or exclusion, a branch the row does not register, a row with no other
/// branch, and a walk that reaches the branch.
pub(crate) struct BranchProof<'a> {
    pub row: RowKey<'a>,
    pub predicate: &'a str,
    pub branch: &'a str,
    pub source: &'a str,
    pub premises: &'a str,
    pub exclusion: &'a str,
    /// The declared test name: the crosswalk line's proof column for the branch.
    pub test: &'a str,
    /// The path of the `#[test]` function (`std::any::type_name_of_val` of the function item, `branch_proof_test!`).
    pub test_path: &'static str,
    /// The walk that test asserts: false when a legal input reaches the branch, or the premises are not the proof's.
    pub executable: fn(premises: &str) -> bool,
}

/// The path of a branch proof test, from the function item itself.
#[cfg(test)]
macro_rules! branch_proof_test {
    ($test:path) => {
        std::any::type_name_of_val(&$test)
    };
}
#[cfg(test)]
pub(crate) use branch_proof_test;

fn valid_test_name(name: &str) -> bool {
    !name.is_empty() && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        && !name.starts_with(|c: char| c.is_ascii_digit())
}

/// Whether `proof` closes the branch `want` of a row whose requirements are `rows`.
pub(crate) fn valid_branch_proof(proof: &BranchProof<'_>, rows: &[&Entry<'_>], want: &Entry<'_>) -> bool {
    proof.row == want.row
        && proof.branch == want.binding.branch
        && proof.predicate == want.binding.predicate
        && proof.source == want.source
        && valid_test_name(proof.test)
        && proof.test == want.proof
        && proof.test_path.rsplit_once("::").is_some_and(|(module, name)| !module.is_empty() && name == proof.test)
        && nonempty(proof.premises)
        && nonempty(proof.exclusion)
        && rows.iter().any(|row| row.binding.branch != proof.branch)
        && (proof.executable)(proof.premises)
}

pub(crate) struct LiveOnlyProof<'a> {
    pub row: RowKey<'a>,
    pub boundary: rdna::seal::registry::SiteOwner<'a>,
    pub reason: &'a str,
    pub reference: &'a str,
}

/// One registered branch of a live row that only the live game can reach (fixm4gap). Its other branches must be
/// witnessed. The branch itself never counts as witnessed: the row is counted LIVE-ONLY and the audit names the branch.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LiveOnlyBranchProof<'a> {
    pub row: RowKey<'a>,
    pub branch: &'a str,
    pub boundary: rdna::seal::registry::SiteOwner<'a>,
    pub reason: &'a str,
    pub reference: &'a str,
}

fn valid_live_only_branch<'e>(proof: &LiveOnlyBranchProof<'_>, mut branches: impl Iterator<Item = &'e str>) -> bool {
    catalogues::known_boundary(proof.boundary)
        && nonempty(proof.boundary.function)
        && nonempty(proof.reason)
        && nonempty(proof.reference)
        && branches.any(|branch| branch == proof.branch)
}

/// The one valid LIVE-ONLY branch proof of `key` over its registered entries, for the replay audit. Two proofs of
/// one row, or a proof of an unregistered branch, give none: the row's open branch stays a gap.
pub(crate) fn live_only_branch_of<'p>(proofs: &Proofs<'p>, key: RowKey<'_>, entries: &[Entry<'_>]) -> Option<&'p LiveOnlyBranchProof<'p>> {
    let live_only: &'p [LiveOnlyBranchProof<'p>] = proofs.live_only_branches;
    let mut matches = live_only.iter().filter(|proof| proof.row == key);
    let proof = matches.next()?;
    (matches.next().is_none() && valid_live_only_branch(proof, entries.iter().map(|entry| entry.binding.branch))).then_some(proof)
}

/// One prescribed input kind of a live row retired through `catalogue/retired.tsv` (its kind section): the row's
/// other kinds are judged as usual, the retired kind is neither registered nor witnessed. Deleting the line unretires it.
pub(crate) struct RetiredKindProof<'a> {
    pub row: RowKey<'a>,
    pub kind: InputKind,
    pub reason: &'a str,
    pub retired_by: &'a str,
    pub test: &'a str,
    pub executable: fn() -> bool,
}

pub(crate) struct RetiredProof<'a> {
    pub row: RowKey<'a>,
    pub replacements: &'a [&'a str],
    pub test: &'a str,
    pub executable: fn() -> bool,
}

fn valid_retirement(proof: &RetiredProof<'_>) -> bool {
    let keys: BTreeSet<_> = proof.replacements.iter().copied().collect();
    !keys.is_empty()
        && keys.len() == proof.replacements.len()
        && keys.iter().all(|key| catalogues::known_producer_row(key))
        && nonempty(proof.test)
        && (proof.executable)()
}

#[derive(Default)]
pub(crate) struct Proofs<'a> {
    pub domains: &'a [DomainProof<'a>],
    pub absent: &'a [AbsentInputProof<'a>],
    pub live_only: &'a [LiveOnlyProof<'a>],
    pub retired: &'a [RetiredProof<'a>],
    pub retired_kinds: &'a [RetiredKindProof<'a>],
    pub live_only_branches: &'a [LiveOnlyBranchProof<'a>],
    pub branches: &'a [BranchProof<'a>],
}

#[derive(Clone, Copy)]
pub(crate) enum AuditMode<'a> {
    Unit { expected: &'a [Input] },
    Replay { capture: u64, expected: &'a [Input] },
}

impl<'a> AuditMode<'a> {
    pub(crate) const UNIT: Self = Self::Unit { expected: &[] };

    fn expected(self) -> &'a [Input] {
        match self {
            Self::Unit { expected } | Self::Replay { expected, .. } => expected,
        }
    }

    fn run(self) -> Run {
        match self {
            Self::Unit { .. } => Run::Fixture,
            Self::Replay { capture, .. } => Run::Replay { capture },
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum Missing {
    NoCommittedEvaluation,
    WrongScenario,
    WrongInputKind,
    WrongInputIdentity,
    WrongClass,
    WrongPredicate,
    WrongOutcome,
    WrongBranch,
    WrongConsumption,
    /// A sealed stop named an absent operand that no valid proof covers.
    UnprovedAbsence,
}

struct Evidence<'a> {
    witness: &'a DecisiveWitness,
    sequence: u64,
    input: &'a Input,
}

fn ordered_writer_valid(writer: &rdna::seal::WriterInput, read: rdna::seal::WriterRead, run: Run) -> bool {
    writer.run == run && writer.bytes.start < writer.bytes.end
        && writer.writer.generation == read.frame && writer.writer.version < read.position
}

fn provenance_valid(input: &Input) -> bool {
    match &input.provenance {
        Provenance::Exact { facts } | Provenance::CommandOperand { facts, .. } => !facts.is_empty(),
        Provenance::TextureDescriptor { .. } => true,
        Provenance::TableLookup { index, entries, slot, partition, .. } => {
            use rdna::seal::TablePartition;
            // RDNA2 Table 45 gives each T# eight dwords. The translation
            // shifts the unsigned byte offset by five and its own count
            // guards the slot load before a zero/nonzero slot is used.
            *index <= u32::MAX >> 5 && *entries <= rdna::translate::IMAGE_TABLE_MAX
                && slot.is_some() == (index < entries)
                && match partition {
                    Some(TablePartition::SelectedSlot) => slot.is_some_and(|slot| input.class == if slot == 0 { "null" } else { "bound" }),
                    Some(TablePartition::IndexExtent) | None => input.class == if index < entries { "inside" } else { "outside" },
                }
        }
        Provenance::DeviceTableLookup { index, entries, slot, .. } => {
            *index <= u32::MAX >> 5 && *entries <= rdna::translate::IMAGE_TABLE_MAX
                && match input.class {
                    "inside" => *index < *entries && slot.is_some(),
                    "outside" => *index >= *entries && slot.is_none(),
                    "bound" => *index < *entries && slot.is_some_and(|slot| slot != 0),
                    "null" => *index < *entries && *slot == Some(0),
                    _ => false,
                }
        }
        Provenance::DispatchIndirect { axis, raw, groups, limit, local_threads, writer } => {
            let names = [["x-within", "x-over"], ["y-within", "y-over"], ["z-within", "z-over"]];
            names.get(usize::from(*axis)).is_some_and(|classes| classes[usize::from(*groups > *limit)] == input.class)
                && local_threads.map_or(*raw == *groups, |local| local != 0 && raw.div_ceil(local) == *groups)
                && writer.as_ref().is_none_or(|(writer, read)| ordered_writer_valid(writer, *read, input.run)
                    && writer.bytes.end.checked_sub(writer.bytes.start) == Some(4))
        }
        Provenance::OrderedWriter { writer, read } => ordered_writer_valid(writer, *read, input.run),
        Provenance::TextureBinding { address, slot, view, image, publication, writer, .. } => {
            *slot != 0 && *view != 0 && *image != 0 && *publication != 0 && writer.as_ref().is_none_or(|writer| {
                *address == Some(writer.bytes.start) && writer.bytes.end.checked_sub(writer.bytes.start) == Some(32)
                    && writer.run == input.run
                    && writer.writer.command < input.occurrence.command
            })
        }
        Provenance::Premise { missing, preserved } => !missing.is_empty() && !preserved.is_empty(),
        Provenance::Tainted(WriterInput {
            writer, bytes, run, ..
        }) => {
            bytes.start < bytes.end
                && *run == input.run
                && writer.command < input.occurrence.command
        }
        Provenance::OrderedWriters { frame, read_position, operands } => {
            *frame != 0 && !operands.is_empty() && operands.iter().all(|operand| {
                operand.bytes.start < operand.bytes.end && operand.run == input.run
                    && operand.writer.generation == *frame && operand.writer.version < *read_position
            })
        }
        Provenance::OrderedImageWriter { writer, bytes, read_position } => {
            bytes.start < bytes.end && writer.generation != 0
                && writer.generation == input.occurrence.generation
                && writer.version < *read_position
        }
        Provenance::Varied {
            domain,
            representative,
            preserved,
        } => !domain.is_empty() && !representative.is_empty() && !preserved.is_empty(),
        Provenance::Device { offer, observation } => {
            *offer == input.device_offer && !observation.is_empty()
        }
        Provenance::Absent { operand, stop, bytes } => nonempty(operand) && nonempty(stop)
            && bytes.as_ref().is_none_or(|bytes| !bytes.is_empty()),
    }
}

fn outcome_matches(actual: Outcome, expected: ExpectedOutcome<'_>) -> bool {
    match (actual, expected) {
        (Outcome::Pass, ExpectedOutcome::Pass) | (Outcome::Fail, ExpectedOutcome::Fail) => true,
        (Outcome::Route(actual), ExpectedOutcome::Route(expected)) => actual == expected,
        _ => false,
    }
}

fn admit(
    event: &Evidence<'_>,
    want: &Entry<'_>,
    mode: AuditMode<'_>,
    exact: Option<&Input>,
    absent: &[AbsentInputProof<'_>],
) -> Result<(), Missing> {
    let input = event.input;
    if input.scenario != want.scenario {
        return Err(Missing::WrongScenario);
    }
    if input.provenance.kind() != want.kind {
        return Err(Missing::WrongInputKind);
    }
    if input.class != want.class {
        return Err(Missing::WrongClass);
    }
    if input.run != mode.run()
        || !provenance_valid(input)
        || exact.is_some_and(|want| want != input)
    {
        return Err(Missing::WrongInputIdentity);
    }
    admit_binding(event.witness, want)?;
    if let Provenance::Absent { operand, stop, .. } = input.provenance {
        // Only the failing arm of the named stop leaves the operand
        // unproduced. A passing stop means the input is present.
        if event.witness.predicate() != stop || event.witness.outcome() != Outcome::Fail {
            return Err(Missing::WrongOutcome);
        }
        if !absent.iter().any(|proof| valid_absence(proof, mode, want, input, operand)) {
            return Err(Missing::UnprovedAbsence);
        }
    }
    Ok(())
}

fn admit_binding(witness: &DecisiveWitness, want: &Entry<'_>) -> Result<(), Missing> {
    if witness.predicate() != want.binding.predicate {
        return Err(Missing::WrongPredicate);
    }
    if !outcome_matches(witness.outcome(), want.binding.outcome) {
        return Err(Missing::WrongOutcome);
    }
    if witness.branch() != want.binding.branch {
        return Err(Missing::WrongBranch);
    }
    if witness.consumption() != want.binding.consumption {
        return Err(Missing::WrongConsumption);
    }
    Ok(())
}

/// Validate a captured native input against the same typed classes and
/// branch binding as the catalogue audit. Its exact capture is separate from
/// the hypothetical P/V obligations exercised by the unit drivers.
pub(crate) fn admits_captured(
    witness: &DecisiveWitness, input: &Input, entries: &[Entry<'_>],
) -> bool {
    input.scenario == "captured"
        && input.provenance.kind() == InputKind::Exact
        && provenance_valid(input)
        && entries.iter().any(|want| {
            input.row == want.row && input.class == want.class && admit_binding(witness, want).is_ok()
        })
}

#[derive(Default)]
struct Count {
    rows: usize,
    witnessed: usize,
    one_sided: usize,
    residual: usize,
    live_only: usize,
    retired: usize,
    gaps: usize,
}

impl Count {
    fn add(&mut self, other: &Self) {
        self.rows += other.rows;
        self.witnessed += other.witnessed;
        self.one_sided += other.one_sided;
        self.residual += other.residual;
        self.live_only += other.live_only;
        self.retired += other.retired;
        self.gaps += other.gaps;
    }
}

pub(crate) struct Audit {
    families: BTreeMap<String, Count>,
    gaps: Vec<String>,
    retired: Vec<String>,
    /// Rows counted LIVE-ONLY on one registered branch, each naming the branch.
    live_only_branches: Vec<String>,
    /// Branches of mixed rows closed by a valid `BranchProof`.
    proved_branches: Vec<String>,
    expected_branches: usize,
    missing_branches: usize,
    expected_classes: usize,
    missing_classes: usize,
    unregistered_kinds: usize,
}

impl Audit {
    pub(crate) fn gap_rows(&self) -> usize {
        self.families.values().map(|family| family.gaps).sum()
    }
    #[cfg(test)]
    pub(crate) fn family_gap_rows(&self, family: &str) -> usize {
        self.families.get(family).map_or(0, |count| count.gaps)
    }

    pub(crate) fn missing(&self) -> &[String] {
        &self.gaps
    }

    pub(crate) fn live_only_branch_rows(&self) -> &[String] {
        &self.live_only_branches
    }

    pub(crate) fn report(&self) -> String {
        let mut report =
            String::from("family | rows | witnessed | one-sided | residual | LIVE-ONLY | retired | gaps\n");
        let mut total = Count::default();
        for (family, count) in &self.families {
            append_count(&mut report, family, count);
            total.add(count);
        }
        append_count(&mut report, "TOTAL", &total);
        writeln!(
            report,
            "classes expected={} missing={} | branch obligations expected={} missing={}",
            self.expected_classes,
            self.missing_classes,
            self.expected_branches,
            self.missing_branches
        )
        .unwrap();
        writeln!(
            report,
            "prescriptions awaiting class and branch registration={}",
            self.unregistered_kinds
        )
        .unwrap();
        if !self.proved_branches.is_empty() {
            writeln!(report, "branches proved unreachable ({}):", self.proved_branches.len()).unwrap();
            for line in &self.proved_branches {
                writeln!(report, "{line}").unwrap();
            }
        }
        if !self.retired.is_empty() {
            writeln!(report, "retired rows ({}):", self.retired.len()).unwrap();
        }
        for row in &self.retired {
            writeln!(report, "{row}").unwrap();
        }
        if !self.live_only_branches.is_empty() {
            writeln!(report, "LIVE-ONLY branches ({}):", self.live_only_branches.len()).unwrap();
        }
        for row in &self.live_only_branches {
            writeln!(report, "{row}").unwrap();
        }
        for gap in &self.gaps {
            writeln!(report, "{gap}").unwrap();
        }
        report
    }
}

fn append_count(report: &mut String, family: &str, count: &Count) {
    writeln!(
        report,
        "{family} | {} | {} | {} | {} | {} | {} | {}",
        count.rows, count.witnessed, count.one_sided, count.residual, count.live_only, count.retired, count.gaps
    )
    .unwrap();
}

fn nonempty(value: &str) -> bool {
    !value.trim().is_empty()
}

fn valid_domain(proof: &DomainProof<'_>, rows: &[&Entry<'_>], direction: Direction) -> bool {
    let classes: BTreeSet<_> = rows.iter().map(|row| (row.scenario, row.class)).collect();
    let all_claimed: BTreeSet<_> = proof.classes.iter().copied().collect();
    proof.direction == direction
        && proof.classes.len() == all_claimed.len()
        && classes == all_claimed
        && nonempty(proof.premises)
        && nonempty(proof.exclusion)
        && rows.iter().all(|row| {
            row.binding.predicate == proof.predicate
                && row.source == proof.source
                && row.proof == proof.test
        })
        && rows.iter().any(|row| row.binding.branch == proof.branch)
        && (proof.executable)(proof.classes, proof.premises)
}

fn valid_absence(
    proof: &AbsentInputProof<'_>,
    mode: AuditMode<'_>,
    want: &Entry<'_>,
    input: &Input,
    operand: &str,
) -> bool {
    // A missing premise, a varying class or a device observation is never
    // absent. A GPU-resident resource is present: every source must be searched
    // and found empty. An unreached native result has no guest bytes and no
    // earlier writer to name; an absent guest operand names exactly the bytes
    // the native stop carried.
    let Provenance::Absent { bytes, .. } = &input.provenance else {
        return false;
    };
    if want.kind != InputKind::Tainted
        || proof.run != mode.run()
        || proof.run != input.run
        || proof.row != input.row
        || proof.consumer != input.occurrence
        || proof.operand != operand
        || proof.bytes.as_ref() != bytes.as_ref()
        || proof.writer.is_some()
        || !nonempty(proof.expected_writer)
        || proof.reference != want.proof
    {
        return false;
    }
    let mut examined = BTreeSet::new();
    for &(source, result) in proof.searched {
        if !examined.insert(source)
            || !matches!(result, SearchResult::Absent(note) if nonempty(note))
        {
            return false;
        }
    }
    [
        SearchSource::CommandCapture,
        SearchSource::HostMappings,
        SearchSource::RunAllWriterVersions,
        SearchSource::StagingAliasPlaneLifetimes,
        SearchSource::GpuResources,
    ]
    .into_iter()
    .all(|source| examined.contains(&source))
}

fn matching_instances<'a>(mode: AuditMode<'a>, want: &Entry<'_>) -> Vec<Option<&'a Input>> {
    let instances: Vec<_> = mode
        .expected()
        .iter()
        .filter(|input| {
            input.row == want.row
                && input.scenario == want.scenario
                && input.class == want.class
                && input.provenance.kind() == want.kind
        })
        .map(Some)
        .collect();
    if instances.is_empty()
        && matches!(mode, AuditMode::Unit { .. })
        && want.kind != InputKind::Tainted
    {
        vec![None]
    } else {
        instances
    }
}

pub(crate) fn report_replay<'a>(
    entries: &[Entry<'_>],
    batches: impl IntoIterator<Item = &'a WitnessBatch>,
    frame_run: Run,
    device_run: Run,
    device_row: RowKey<'_>,
    text: &mut String,
) {
    let mut registry = BTreeMap::<_, Vec<_>>::new();
    for entry in entries {
        registry.entry(entry.row).or_default().push(entry);
    }
    let mut matched = 0;
    let mut invalid = 0;
    let mut unobserved = 0;
    for (batch_id, batch) in batches.into_iter().enumerate() {
        let mut attempts: BTreeMap<_, _> = batch.replay_attempts()
            .filter(|(_, input)| input.row.family == "wifcomp")
            .map(|(sequence, input)| (sequence, (input, false)))
            .collect();
        for (witness, sequence, input) in batch.events().filter(|(_, _, input)| input.row.family == "wifcomp") {
            let run = if input.row == device_row { device_run } else { frame_run };
            let accepted = attempts.get_mut(&sequence).is_some_and(|(expected, adopted)| {
                if *expected == input && input.run == run && provenance_valid(input)
                    && registry.get(&input.row).is_some_and(|rows| {
                        rows.iter().any(|row| admit_binding(witness, row).is_ok())
                    })
                {
                    *adopted = true;
                    true
                } else {
                    false
                }
            });
            if accepted { matched += 1; } else { invalid += 1; }
            let (file, line, column) = witness.site();
            let _ = writeln!(text,
                "compute_seal accepted={accepted} batch={batch_id} evaluation={sequence} row={:?} scenario={} class={} capture={:?} occurrence={:?} offer={} specialization={:?} provenance={:?} predicate={} branch={} outcome={:?} consumer={} site={file}:{line}:{column}",
                input.row, input.scenario, input.class, input.run, input.occurrence, input.device_offer,
                input.specialization, input.provenance, witness.predicate(), witness.branch(), witness.outcome(), witness.consumption());
        }
        for (sequence, (input, observed)) in attempts {
            if !observed {
                unobserved += 1;
                let _ = writeln!(text, "compute_seal unobserved batch={batch_id} evaluation={sequence} row={:?} scenario={} class={} capture={:?} occurrence={:?}",
                    input.row, input.scenario, input.class, input.run, input.occurrence);
            }
        }
    }
    let _ = writeln!(text, "compute_seal_replay matched={matched} invalid={invalid} unobserved={unobserved}");
}

fn display_key<'a>(key: RowKey<'a>) -> impl fmt::Display + 'a {
    struct Key<'a>(RowKey<'a>);
    impl fmt::Display for Key<'_> {
        fn fmt(&self, output: &mut fmt::Formatter<'_>) -> fmt::Result {
            let row = self.0;
            write!(
                output,
                "{} | {} | {} | part={} | prerequisite={}",
                row.family, row.owner, row.check, row.part, row.prerequisite
            )
        }
    }
    Key(key)
}

fn missing_evidence(
    report: &mut Vec<String>,
    want: &Entry<'_>,
    occurrence: Option<Occurrence>,
    nearest: Option<(Missing, &Evidence<'_>)>,
) {
    let key = display_key(want.row);
    let (reason, actual) = nearest.map_or(
        (Missing::NoCommittedEvaluation, String::from("none")),
        |(reason, event)| {
            let (file, line, column) = event.witness.site();
            (
                reason,
                format!(
                    "{} {} {:?} eval={} {file}:{line}:{column}",
                    event.input.provenance.kind().code(),
                    event.witness.branch(),
                    event.witness.outcome(),
                    event.sequence
                ),
            )
        },
    );
    report.push(format!(
        "{key} | scenario={} class={} branch={} outcome={:?} occurrence={occurrence:?} | prescribed={} actual={actual} | {reason:?} | proof={}",
        want.scenario, want.class, want.binding.branch, want.binding.outcome, want.kind.code(), want.proof,
    ));
}

pub(crate) fn verify<'a>(
    rows: impl IntoIterator<Item = Row<'a>>,
    entries: &'a [Entry<'a>],
    batches: impl IntoIterator<Item = &'a WitnessBatch>,
    mode: AuditMode<'a>,
    proofs: &Proofs<'a>,
) -> Result<Audit, String> {
    verify_with_recording_gaps(rows, entries, batches, mode, proofs, BTreeMap::new())
}

/// The recording audit can disprove a row even if other occurrences
/// supplied both of its sealed outcomes.
pub(crate) fn verify_with_recording_gaps<'a>(
    rows: impl IntoIterator<Item = Row<'a>>,
    entries: &'a [Entry<'a>],
    batches: impl IntoIterator<Item = &'a WitnessBatch>,
    mode: AuditMode<'a>,
    proofs: &Proofs<'a>,
    mut recording_gaps: BTreeMap<RowKey<'a>, Vec<String>>,
) -> Result<Audit, String> {
    let mut by_row: BTreeMap<_, (Row<'a>, Vec<_>)> = BTreeMap::new();
    for row in rows {
        if by_row.insert(row.key, (row, Vec::new())).is_some() {
            return Err(format!("duplicate catalogue key {}", display_key(row.key)));
        }
    }
    if by_row.is_empty() {
        return Err("seal audit has no catalogue rows".into());
    }
    if let Some(row) = recording_gaps.keys().find(|row| !by_row.contains_key(*row)) {
        return Err(format!("unregistered recording gap: {}", display_key(*row)));
    }
    for entry in entries {
        by_row
            .get_mut(&entry.row)
            .ok_or_else(|| {
                format!(
                    "seal crosswalk key missing from catalogue: {}",
                    display_key(entry.row)
                )
            })?
            .1
            .push(entry);
    }
    let mut evidence = BTreeMap::<_, Vec<_>>::new();
    for batch in batches {
        for (witness, sequence, input) in batch.events() {
            if !by_row.contains_key(&input.row) {
                // A replay frame's batches carry every family's evidence. An audit of one family
                // leaves another registered family's rows to that family's own audit.
                if matches!(mode, AuditMode::Replay { .. })
                    && catalogues::FAMILIES.contains(&input.row.family)
                    && by_row.values().all(|(row, _)| row.key.family != input.row.family)
                {
                    continue;
                }
                return Err(format!(
                    "unregistered evidence row: {}",
                    display_key(input.row)
                ));
            }
            evidence.entry(input.row).or_default().push(Evidence {
                witness,
                sequence,
                input,
            });
        }
    }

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
    for (key, (row, requirements)) in by_row {
        let count = audit.families.entry(key.family.into()).or_default();
        count.rows += 1;
        let row_events = evidence.get(&key).map(Vec::as_slice).unwrap_or_default();
        if row.retired {
            let mut matches = proofs.retired.iter().filter(|proof| proof.row == key);
            if let Some(proof) = matches.next().filter(|proof| valid_retirement(proof))
                && matches.next().is_none() && requirements.is_empty() && row_events.is_empty()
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
        let mut domain_proofs = proofs.domains.iter().filter(|proof| proof.row == key);
        let domain = domain_proofs.next();
        if let Some(proof) = domain
            && let Direction::DeviceReportsAtBatch { batch } = proof.direction
            && domain_proofs.next().is_none()
            && row.kinds == "G"
            && requirements.is_empty()
            && row_events.is_empty()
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
        // Obligations closed by a sealed stop over a proved absent operand.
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
        for want in &requirements {
            let class = (want.scenario, want.kind, want.class);
            classes.insert(class);
            // A branch proved unreachable over the legal domain owes no witness, and must not have one.
            if row_events.iter().all(|event| event.witness.branch() != want.binding.branch)
                && proofs.branches.iter().any(|proof| valid_branch_proof(proof, &requirements, want))
            {
                audit.proved_branches.push(format!("BRANCH-PROOF {} | branch={} | test={}",
                    display_key(key), want.binding.branch, want.proof));
                continue;
            }
            let instances = matching_instances(mode, want);
            audit.expected_branches += instances.len().max(1);
            let live_only = live_only_branch.is_some_and(|proof| proof.branch == want.binding.branch);
            if instances.is_empty() {
                if live_only {
                    live_only_open += 1;
                } else {
                    audit.missing_branches += 1;
                    missing_classes.insert(class);
                    missing_evidence(&mut row_gaps, want, None, None);
                }
            }
            for instance in instances {
                let mut nearest = None;
                let committed =
                    row_events
                        .iter()
                        .any(|event| match admit(event, want, mode, instance, proofs.absent) {
                            Ok(()) => {
                                if matches!(event.input.provenance, Provenance::Absent { .. }) {
                                    absent_closed.push(*want);
                                }
                                true
                            }
                            Err(reason) => {
                                if nearest.is_none_or(|(prior, _)| reason > prior) {
                                    nearest = Some((reason, event));
                                }
                                false
                            }
                        });
                if !committed && live_only {
                    live_only_open += 1;
                } else if !committed {
                    audit.missing_branches += 1;
                    missing_classes.insert(class);
                    missing_evidence(
                        &mut row_gaps,
                        want,
                        instance.map(|input| input.occurrence),
                        nearest,
                    );
                }
            }
        }
        audit.expected_classes += classes.len();
        audit.missing_classes += missing_classes.len();
        let mut unregistered: Vec<_> = row_kinds.difference(&registered_kinds).copied().collect();
        // fixm4gap: a kind retired in `retired.tsv` is not registered and has no witness; its test must pass.
        for proof in proofs.retired_kinds.iter().filter(|proof| proof.row == key) {
            let kind_events = row_events.iter().any(|event| event.input.provenance.kind() == proof.kind);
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
        let inaccessible = domain.is_some_and(|proof| {
            requirements.is_empty()
                && proof.direction == Direction::UpstreamInaccessible
                && proof.classes.is_empty()
                && nonempty(proof.premises)
                && nonempty(proof.exclusion)
                && nonempty(proof.test)
                && proof.source == row.source
                && (proof.executable)(proof.classes, proof.premises)
                && proof.earlier_stop.is_some_and(|earlier| {
                    let mut suppressed = mode
                        .expected()
                        .iter()
                        .filter(|input| input.row == key)
                        .peekable();
                    suppressed.peek().is_some()
                        && suppressed.all(|target| {
                            proof.stop_inputs.iter().any(|stop| {
                                stop.run == target.run
                                    && stop.run == mode.run()
                                    && stop.occurrence == target.occurrence
                                    && stop.device_offer == target.device_offer
                                    && stop.specialization == target.specialization
                                    && evidence.get(&stop.row).is_some_and(|events| {
                                        events.iter().any(|event| {
                                            event.input == stop
                                                && event.witness.branch() == earlier
                                                && event.witness.outcome() == Outcome::Fail
                                        })
                                    })
                            })
                        })
                })
        });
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
            // The present case must fall to the stop's own registered pass arm: another
            // row's, or this row's own (every entry of this row is a requirement, and
            // row_gaps being empty proves it witnessed).
            let unpaired: Vec<_> = absent_closed.iter().filter(|want| {
                !entries.iter().any(|other| other.binding.predicate == want.binding.predicate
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
                if domain.is_some_and(|proof| valid_domain(proof, &requirements, direction)) {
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
                    && row_events.iter().all(|event| {
                        event.input.occurrence.command == crate::gpu::native_frame::issue::seam::Unrun::NO_CMD
                            && event.input.provenance.kind() == InputKind::Device
                    })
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
