//! Return-site evidence for replay diagnostics. The host seal check is part of both builds.
//! See the join126 seal plan, "Sealed type and macro" and "Shadow types".

use std::ops::Range;

pub mod registry;
pub use registry::{InputKind, RowKey};

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Outcome {
    Pass,
    Fail,
    Route(&'static str),
}

/// An occurrence and a resource generation are distinct, even at the same guest address.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Occurrence {
    pub command: u64,
    pub version: u64,
    pub generation: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Run {
    Fixture,
    Replay { capture: u64 },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WriterInput {
    pub writer: Occurrence,
    pub bytes: Range<u64>,
    pub fence_epoch: u64,
    pub run: Run,
}

/// The writer log's frame-local clock, held at the consumer's read.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WriterRead {
    pub frame: u64,
    pub position: u64,
}

/// Supplied by the evaluator's operand provider before entering the predicate.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Provenance {
    Exact {
        facts: &'static str,
    },
    /// An exact value provided by the native command at this operand site.
    CommandOperand {
        facts: &'static str,
        resource: Option<usize>,
        element: Option<u64>,
        operand: Option<usize>,
    },
    /// A selector supplied by an active invocation against this command's table.
    /// A partition is attached when the probe reserved both legal input classes.
    TableLookup {
        launch: u64,
        resource: usize,
        image_pc: u32,
        load_pc: u32,
        index: u32,
        entries: u32,
        slot: Option<u32>,
        partition: Option<TablePartition>,
    },
    DeviceTableLookup {
        resource: usize,
        index: u32,
        entries: u32,
        slot: Option<u32>,
    },
    DispatchIndirect {
        axis: u8,
        raw: u32,
        groups: u32,
        limit: u32,
        local_threads: Option<u32>,
        writer: Option<(WriterInput, WriterRead)>,
    },
    TextureDescriptor {
        resource: usize,
        element: Option<u64>,
        words: [u32; 8],
        storage: bool,
    },
    /// The command-time view of a device-resolved T#. Its producer
    /// version exists only when the caller recorded that exact writer.
    TextureBinding {
        launch: u64,
        resource: usize,
        element: Option<usize>,
        address: Option<u64>,
        binding: u32,
        slot: u32,
        view: u64,
        image: u64,
        declared_layout: i32,
        actual_layout: i32,
        publication: u64,
        words: [u32; 8],
        writer: Option<WriterInput>,
    },
    Premise {
        missing: &'static str,
        preserved: &'static str,
    },
    Tainted(WriterInput),
    OrderedWriter { writer: WriterInput, read: WriterRead },
    /// Complete earlier fence-backed operands supplied by the frame's ordered writer log.
    OrderedWriters {
        frame: u64,
        read_position: u64,
        /// Shared: the decisions of one read (a table's slots) carry the same operands without copying them.
        operands: std::sync::Arc<[WriterInput]>,
    },
    /// The image consumer read a range held in the executed-write index.
    /// Positions are ordered on the frame clock, including across queues.
    OrderedImageWriter {
        writer: Occurrence,
        bytes: Range<u64>,
        read_position: u64,
    },
    Varied {
        domain: &'static str,
        representative: &'static str,
        preserved: &'static str,
    },
    Device {
        offer: u64,
        observation: &'static str,
    },
    /// A consumer input that exists nowhere at this command version. The
    /// provider names the operand and the native stop predicate whose
    /// failing arm leaves it unproduced, before that predicate runs.
    Absent {
        operand: &'static str,
        stop: &'static str,
        /// The operand's guest bytes when it has any (an absent program's range); an unreached native result has none.
        bytes: Option<Range<u64>>,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TablePartition {
    IndexExtent,
    SelectedSlot,
}

impl Provenance {
    pub fn kind(&self) -> InputKind {
        match self {
            Self::Exact { .. } | Self::CommandOperand { .. } | Self::TextureDescriptor { .. }
            | Self::TableLookup { partition: None, .. } => InputKind::Exact,
            Self::Premise { .. } => InputKind::Premise,
            Self::Tainted(_) | Self::OrderedWriter { .. } | Self::OrderedWriters { .. } | Self::OrderedImageWriter { .. }
            | Self::TextureBinding { writer: Some(_), .. }
            | Self::DispatchIndirect { writer: Some(_), .. } | Self::Absent { .. } => InputKind::Tainted,
            Self::TextureBinding { writer: None, .. } => InputKind::Exact,
            Self::Varied { .. } | Self::TableLookup { partition: Some(_), .. }
            | Self::DispatchIndirect { writer: None, .. } => InputKind::Varied,
            Self::Device { .. } | Self::DeviceTableLookup { .. } => InputKind::Device,
        }
    }
}

/// All identifying data travels with the evaluation from provider to consumer.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Input {
    pub row: RowKey<'static>,
    pub scenario: &'static str,
    pub class: &'static str,
    pub occurrence: Occurrence,
    pub run: Run,
    pub provenance: Provenance,
    pub device_offer: u64,
    pub specialization: &'static str,
}

fn file_matches(actual: &str, registered: &str) -> bool {
    if let Some(prefix_len) = actual.len().checked_sub(registered.len()) {
        let (prefix, suffix) = actual.as_bytes().split_at(prefix_len);
        if (prefix.is_empty() || matches!(prefix.last(), Some(b'/' | b'\\')))
            && suffix.iter().zip(registered.bytes())
                .all(|(&actual, expected)| actual == expected || (actual == b'\\' && expected == b'/'))
        {
            return true;
        }
    }
    if !actual.split(['/', '\\']).any(|part| part == "..") {
        return false;
    }

    // Rust preserves lexical #[path] components in file!(). The host
    // registry normalizes them. Compare whole components after resolving them.
    let mut parts = Vec::new();
    for part in actual.split(['/', '\\']) {
        match part {
            "" | "." => {}
            ".." => {
                if parts.pop().is_none() {
                    return false;
                }
            }
            part => parts.push(part),
        }
    }
    let mut actual = parts.into_iter().rev();
    registered.rsplit('/').all(|expected| actual.next() == Some(expected))
}

#[cfg(test)]
#[test]
fn seal_paths_normalize_the_native_store_module_alias() {
    const DIRECT: &str = "crates/runtime/src/gpu/direct/store/compute.rs";
    assert!(file_matches(r"crates\runtime\src\gpu\native_pass\..\direct\store\compute.rs", DIRECT));
    assert!(file_matches("/remapped/crates/runtime/src/gpu/native_pass/../direct/store/compute.rs", DIRECT));
    assert!(!file_matches("crates/runtime/src/gpu/native_pass/../other/store/compute.rs", DIRECT));
    assert!(!file_matches("different/../direct/store/compute.rs", DIRECT));
    assert!(!file_matches("altcrates/runtime/src/gpu/direct/store/compute.rs", DIRECT));
}

#[derive(Clone, Copy, Debug)]
struct Site {
    id: &'static str,
    module: &'static str,
    file: &'static str,
    line: u32,
    column: u32,
}

impl Site {
    fn check(&self, location: (&str, &str, u32, u32), caller: &std::panic::Location<'_>) {
        let (module, file, line, column) = location;
        assert!(
            module == self.module
                && file_matches(file, self.file)
                && line == self.line
                && column == self.column
                && caller.file() == file
                && caller.line() == line
                && caller.column() == column,
            "seal site {} did not originate at its registered source span",
            self.id
        );
    }
}

#[derive(Debug)]
struct Branch {
    site: Site,
    predicate: &'static str,
    consumption: usize,
    outcome: Outcome,
}

include!(concat!(env!("OUT_DIR"), "/seal_keys.rs"));

#[derive(Debug)]
pub struct DecisiveWitness {
    branch: &'static Branch,
    evaluation: usize,
    origin: Option<u64>,
}

impl DecisiveWitness {
    fn new(branch: &'static Branch, evaluation: usize, origin: Option<u64>) -> Self {
        DecisiveWitness {
            branch,
            evaluation,
            origin,
        }
    }

    pub fn predicate(&self) -> &'static str {
        self.branch.predicate
    }
    pub fn branch(&self) -> &'static str {
        self.branch.site.id
    }
    pub fn outcome(&self) -> Outcome {
        self.branch.outcome
    }
    pub fn consumption(&self) -> &'static str {
        CONSUMPTIONS[self.branch.consumption].id
    }
    pub fn cached_origin(&self) -> Option<u64> {
        self.origin
    }

    pub fn site(&self) -> (&'static str, u32, u32) {
        (
            self.branch.site.file,
            self.branch.site.line,
            self.branch.site.column,
        )
    }
}

/// Committed events reference their original evaluation. Neither a witness nor a
/// batch can be rebound to a different command, slot, scenario, or writer version.
struct CommittedEvaluation {
    sequence: u64,
    input: Input,
    related: Vec<Input>,
    events: Range<usize>,
}

#[derive(Default)]
pub struct WitnessBatch {
    next: u64,
    replay_attempts: Vec<(u64, Input)>,
    evaluations: Vec<CommittedEvaluation>,
    events: Vec<DecisiveWitness>,
    scratch_evaluations: Vec<CommittedEvaluation>,
    scratch_events: Vec<DecisiveWitness>,
}

impl WitnessBatch {
    /// Keep the input request provisional while its native reader may
    /// discover that an earlier writer made the bytes unproved.
    pub fn while_proved<T>(&mut self, run: impl FnOnce(&mut Self) -> T, still_proved: impl FnOnce() -> bool) -> T {
        let previous_evaluations = self.evaluations.len();
        let previous_events = self.events.len();
        let previous_attempts = self.replay_attempts.len();
        let result = run(self);
        if !still_proved() {
            self.evaluations.truncate(previous_evaluations);
            self.events.truncate(previous_events);
            self.replay_attempts.truncate(previous_attempts);
        }
        result
    }

    pub fn replay_attempts(&self) -> impl Iterator<Item = (u64, &Input)> {
        self.replay_attempts.iter().map(|(sequence, input)| (*sequence, input))
    }

    pub fn events(&self) -> impl Iterator<Item = (&DecisiveWitness, u64, &Input)> {
        self.events.iter().flat_map(|event| {
            let evaluation = &self.evaluations[event.evaluation];
            std::iter::once(&evaluation.input)
                .chain(&evaluation.related)
                .map(move |input| (event, evaluation.sequence, input))
        })
    }

    /// Move every committed evaluation, event and replay attempt out, in order, for a consumer that
    /// folds them; the sequence counter stays, so later evaluations keep unique sequences and cache
    /// links. Call only between evaluations (a `while_proved` window or a pending evaluation keeps
    /// its own indices into this batch).
    pub fn take_committed(&mut self) -> Self {
        Self {
            next: 0,
            replay_attempts: std::mem::take(&mut self.replay_attempts),
            evaluations: std::mem::take(&mut self.evaluations),
            events: std::mem::take(&mut self.events),
            scratch_evaluations: Vec::new(),
            scratch_events: Vec::new(),
        }
    }

    /// Committed decisive witnesses (a cheap length, without related inputs).
    pub fn committed_len(&self) -> usize {
        self.events.len()
    }

    /// Held size: (events as `events()` yields them, bytes of the committed storage by capacity and
    /// the inputs' inline size; shared heap parts of a provenance are not counted).
    pub fn held(&self) -> (usize, usize) {
        use std::mem::size_of;
        let related: usize = self.evaluations.iter().map(|evaluation| evaluation.related.capacity()).sum();
        let events = self.events.iter()
            .map(|event| 1 + self.evaluations[event.evaluation].related.len()).sum();
        let bytes = self.replay_attempts.capacity() * size_of::<(u64, Input)>()
            + self.evaluations.capacity() * size_of::<CommittedEvaluation>()
            + related * size_of::<Input>()
            + self.events.capacity() * size_of::<DecisiveWitness>();
        (events, bytes)
    }

    /// Join completed evaluations with their original inputs and cache links.
    pub fn append(&mut self, mut other: Self) {
        self.append_scratch(&mut other);
    }

    /// Lend empty storage to a producer that must run without holding the
    /// collector lock. Its evaluations retain the inputs supplied at entry.
    pub fn take_scratch(&mut self) -> Self {
        Self {
            evaluations: std::mem::take(&mut self.scratch_evaluations),
            events: std::mem::take(&mut self.scratch_events),
            ..Self::default()
        }
    }

    /// Publish committed local evaluations in order. The mutable borrow of
    /// the scratch batch guarantees no evaluation is still pending.
    pub fn append_scratch(&mut self, scratch: &mut Self) {
        let sequence = self.next;
        self.next = sequence
            .checked_add(std::mem::take(&mut scratch.next))
            .expect("seal evaluation sequence exhausted");
        self.replay_attempts.extend(scratch.replay_attempts.drain(..).map(|(index, input)| (index + sequence, input)));
        let evaluation_base = self.evaluations.len();
        let event_base = self.events.len();
        self.evaluations.extend(scratch.evaluations.drain(..).map(|mut record| {
            record.sequence += sequence;
            record.events = record.events.start + event_base..record.events.end + event_base;
            record
        }));
        self.events.extend(scratch.events.drain(..).map(|mut event| {
            event.evaluation += evaluation_base;
            event.origin = event.origin.map(|origin| origin + sequence);
            event
        }));
    }

    pub fn return_scratch(&mut self, mut scratch: Self) {
        self.append_scratch(&mut scratch);
        if scratch.evaluations.capacity() > self.scratch_evaluations.capacity() {
            self.scratch_evaluations = scratch.evaluations;
        }
        if scratch.events.capacity() > self.scratch_events.capacity() {
            self.scratch_events = scratch.events;
        }
    }
}

#[derive(Debug)]
pub struct SurveyVisit {
    pub row: RowKey<'static>,
    pub operand: &'static str,
}

#[derive(Debug)]
pub struct Estimate {
    pub row: RowKey<'static>,
    pub outcome: Outcome,
    pub premises: &'static str,
}

#[derive(Debug)]
pub struct PartitionVisit {
    pub row: RowKey<'static>,
    pub class: &'static str,
    pub kind: &'static str,
}

#[derive(Default)]
pub struct Shadows {
    surveys: Vec<SurveyVisit>,
    estimates: Vec<Estimate>,
    partitions: Vec<PartitionVisit>,
}

impl Shadows {
    pub fn survey(&mut self, visit: SurveyVisit) {
        self.surveys.push(visit);
    }
    pub fn estimate(&mut self, estimate: Estimate) {
        self.estimates.push(estimate);
    }
    pub fn partition(&mut self, visit: PartitionVisit) {
        self.partitions.push(visit);
    }
    pub fn surveys(&self) -> &[SurveyVisit] {
        &self.surveys
    }
    pub fn estimates(&self) -> &[Estimate] {
        &self.estimates
    }
    pub fn partitions(&self) -> &[PartitionVisit] {
        &self.partitions
    }
}

pub struct Off;
pub struct On;

mod private {
    use super::{Branch, EvaluationPolicy};

    pub(super) trait Sealed: Sized {
        fn stage(pending: &mut <Self as EvaluationPolicy>::Pending<'_>, branch: &'static Branch)
        where
            Self: EvaluationPolicy;
        fn commit(
            pending: &mut <Self as EvaluationPolicy>::Pending<'_>,
            consumption: usize,
            key: Key,
        ) where
            Self: EvaluationPolicy;
    }

    /// Only this module's parent, the seal, can issue this key.
    pub(super) struct Key;
}

#[allow(private_bounds)]

/// The associated state is unit for Off, including while an evaluation is in scope.
pub trait EvaluationPolicy: private::Sealed + 'static {
    const SEALED_EVALUATION: bool;
    type Batch: Default;
    #[doc(hidden)]
    type Pending<'a>;

    #[doc(hidden)]
    fn begin(batch: &mut Self::Batch, input: impl FnOnce() -> Input) -> Self::Pending<'_>;
}

pub struct Evaluation<'a, P: EvaluationPolicy> {
    pending: P::Pending<'a>,
}

impl<'a, P: EvaluationPolicy> Evaluation<'a, P> {
    #[inline(always)]
    pub fn begin(batch: &'a mut P::Batch, input: impl FnOnce() -> Input) -> Self {
        Self {
            pending: P::begin(batch, input),
        }
    }
}

/// Rows attributed to one production consumption point, selected before
/// entering it. The checked source branch determines which supplied row
/// receives the adopted decision.
pub type CommandRows = std::collections::BTreeMap<&'static str, RowKey<'static>>;

/// The producer ran, but the binding has yet to adopt the return value.
pub struct PendingDecision {
    input: Input,
    command_rows: Option<&'static CommandRows>,
    events: Vec<DecisiveWitness>,
    related: Vec<Input>,
}

impl<'a> Evaluation<'a, On> {
    pub fn begin_command(batch: &'a mut WitnessBatch, input: Input, rows: &'static CommandRows) -> Self {
        let mut evaluation = Self::begin(batch, || input);
        evaluation.pending.command_rows = Some(rows);
        evaluation
    }

    pub fn defer(mut self) -> PendingDecision {
        let PendingInputs::Single { input, .. } =
            std::mem::replace(&mut self.pending.inputs, PendingInputs::Consumed)
        else {
            panic!("only pending single evaluations can be deferred");
        };
        PendingDecision {
            input,
            command_rows: self.pending.command_rows,
            events: self.pending.batch.events.split_off(self.pending.first),
            related: std::mem::take(&mut self.pending.related),
        }
    }

    pub fn resume(batch: &'a mut WitnessBatch, pending: PendingDecision) -> Self {
        let mut evaluation = Self::begin(batch, || pending.input);
        evaluation.pending.command_rows = pending.command_rows;
        evaluation.pending.related = pending.related;
        let index = evaluation.pending.batch.evaluations.len();
        evaluation.pending.batch.events.extend(pending.events.into_iter().map(|mut event| {
            event.evaluation = index;
            event
        }));
        evaluation
    }

    /// Bind other catalogue obligations of this same native operation before it
    /// runs. Each describes the same operands at the same command occurrence.
    pub fn with_related_inputs(mut self, related: Vec<Input>) -> Self {
        let PendingInputs::Single { input, .. } = &self.pending.inputs else {
            panic!("related inputs require a pending single evaluation");
        };
        assert_eq!(self.pending.first, self.pending.batch.events.len());
        for (index, other) in related.iter().enumerate() {
            assert!(
                other.occurrence == input.occurrence
                    && other.run == input.run
                    && other.device_offer == input.device_offer
                    && other.specialization == input.specialization
                    && other.row != input.row
                    && !related[..index].iter().any(|prior| prior.row == other.row),
                "related seal input must describe the same occurrence and a distinct row"
            );
        }
        self.pending.related = related;
        self
    }

    /// Several native guards may feed one consumer. Bind their inputs
    /// before evaluating any of them and publish only the selected guards
    /// when that same consumer adopts the result.
    pub fn begin_routed(
        batch: &'a mut WitnessBatch, mut inputs: Vec<(&'static str, Input)>,
    ) -> Evaluation<'a, On> {
        inputs.sort_unstable_by_key(|(predicate, _)| *predicate);
        assert!(inputs.windows(2).all(|pair| pair[0].0 != pair[1].0), "duplicate seal input predicate");
        let first = batch.events.len();
        let inputs = inputs.into_iter().map(|(predicate, input)| RoutedInput {
            predicate, input, sequence: batch.next_sequence(),
        }).collect();
        Evaluation {
            pending: Pending { batch, first, inputs: PendingInputs::Routed(inputs), related: Vec::new(), command_rows: None },
        }
    }

    /// Stage a previously consumed decision of this submission. The current
    /// consumer must still adopt it at the original registered consumption
    /// point. Input equality includes capture, command and writer generations,
    /// the device offer, part, and specialization.
    pub fn reuse_cached(&mut self, origin: u64) -> bool {
        let pending = &mut self.pending;
        if pending.command_rows.is_some() {
            return false;
        }
        let PendingInputs::Single { input, .. } = &pending.inputs else {
            return false;
        };
        if pending.first != pending.batch.events.len() {
            return false;
        }
        let evaluations = &pending.batch.evaluations;
        let Ok(index) = evaluations.binary_search_by_key(&origin, |eval| eval.sequence) else {
            return false;
        };
        let record = &evaluations[index];
        if &record.input != input || record.related != pending.related {
            return false;
        }
        for index in record.events.clone() {
            let original = &pending.batch.events[index];
            let branch = original.branch;
            let root_origin = original.origin.or(Some(origin));
            pending
                .batch
                .events
                .push(DecisiveWitness::new(branch, evaluations.len(), root_origin));
        }
        true
    }
}

impl Evaluation<'_, Off> {
    #[inline(always)]
    pub fn off() -> Self {
        Self { pending: () }
    }
}

impl EvaluationPolicy for Off {
    const SEALED_EVALUATION: bool = false;
    type Batch = ();
    type Pending<'a> = ();

    #[inline(always)]
    fn begin(_: &mut (), _: impl FnOnce() -> Input) {}
}

impl private::Sealed for Off {
    #[inline(always)]
    fn stage(_: &mut (), _: &'static Branch) {}
    #[inline(always)]
    fn commit(_: &mut (), _: usize, _: private::Key) {}
}

#[doc(hidden)]
pub struct Pending<'a> {
    batch: &'a mut WitnessBatch,
    first: usize,
    inputs: PendingInputs,
    related: Vec<Input>,
    command_rows: Option<&'static CommandRows>,
}

enum PendingInputs {
    Single { sequence: u64, input: Input },
    Routed(Vec<RoutedInput>),
    Consumed,
}

struct RoutedInput {
    predicate: &'static str,
    input: Input,
    sequence: u64,
}


impl Drop for Pending<'_> {
    fn drop(&mut self) {
        if !matches!(self.inputs, PendingInputs::Consumed) {
            self.batch.events.truncate(self.first);
        }
    }
}

impl WitnessBatch {
    fn next_sequence(&mut self) -> u64 {
        let sequence = self.next;
        self.next = sequence.checked_add(1).expect("seal evaluation sequence exhausted");
        sequence
    }
}

impl EvaluationPolicy for On {
    const SEALED_EVALUATION: bool = true;
    type Batch = WitnessBatch;
    type Pending<'a> = Pending<'a>;

    fn begin(batch: &mut WitnessBatch, input: impl FnOnce() -> Input) -> Pending<'_> {
        let input = input();
        let sequence = batch.next_sequence();
        if matches!(input.run, Run::Replay { .. }) {
            batch.replay_attempts.push((sequence, input.clone()));
        }
        let first = batch.events.len();
        Pending { batch, first, inputs: PendingInputs::Single { sequence, input }, related: Vec::new(), command_rows: None }
    }
}

impl private::Sealed for On {
    fn stage(pending: &mut Pending<'_>, branch: &'static Branch) {
        let index = match &pending.inputs {
            PendingInputs::Single { .. } => pending.batch.evaluations.len(),
            PendingInputs::Routed(inputs) => {
                let Ok(index) = inputs.binary_search_by_key(&branch.predicate, |input| input.predicate) else {
                    return;
                };
                index
            }
            PendingInputs::Consumed => panic!("seal event after consumption"),
        };
        pending.batch.events.push(DecisiveWitness::new(branch, index, None));
    }

    fn commit(pending: &mut Pending<'_>, consumption: usize, _: private::Key) {
        let batch = &mut *pending.batch;
        assert!(
            batch.events[pending.first..].iter()
                .all(|event| event.branch.consumption == consumption),
            "seal decision reached a different consumer"
        );
        match std::mem::replace(&mut pending.inputs, PendingInputs::Consumed) {
            PendingInputs::Single { sequence, input } => {
                if let Some(rows) = pending.command_rows {
                    let first = pending.first;
                    assert!(pending.related.is_empty(), "command rows and related rows are separate scopes");
                    let mut write = first;
                    for read in first..batch.events.len() {
                        let event = &batch.events[read];
                        let Some(&row) = rows.get(event.branch()) else {
                            continue;
                        };
                        let sequence = if write == first {
                            sequence
                        } else {
                            batch.next_sequence()
                        };
                        let mut operand = input.clone();
                        operand.row = row;
                        batch.events.swap(write, read);
                        batch.events[write].evaluation = batch.evaluations.len();
                        batch.evaluations.push(CommittedEvaluation {
                            sequence,
                            input: operand,
                            related: Vec::new(),
                            events: write..write + 1,
                        });
                        write += 1;
                    }
                    batch.events.truncate(write);
                    return;
                }
                if pending.first < batch.events.len() {
                    batch.evaluations.push(CommittedEvaluation {
                        sequence, input, related: std::mem::take(&mut pending.related),
                        events: pending.first..batch.events.len(),
                    });
                }
            }
            PendingInputs::Routed(inputs) => {
                batch.events[pending.first..].sort_by_key(|event| event.evaluation);
                let mut first = pending.first;
                for (slot, RoutedInput { input, sequence, .. }) in inputs.into_iter().enumerate() {
                    let tail = &mut batch.events[first..];
                    let end = tail.partition_point(|event| event.evaluation == slot);
                    if end != 0 {
                        for event in &mut tail[..end] {
                            event.evaluation = batch.evaluations.len();
                        }
                        batch.evaluations.push(CommittedEvaluation {
                            sequence, input, related: Vec::new(), events: first..first + end,
                        });
                        first += end;
                    }
                }
                assert_eq!(first, batch.events.len(), "unscoped seal input");
            }
            PendingInputs::Consumed => panic!("seal evaluation consumed twice"),
        }
    }
}

/// The checked marker sites carried by the ephemeral table shader. Merely
/// translating the shader produces no decisive witness.
#[derive(Clone, Copy, Debug, Default)]
pub struct TableProbeSeal {
    markers: [Option<&'static Branch>; 9],
}

pub(crate) struct TableProbeEmission;

impl EvaluationPolicy for TableProbeEmission {
    const SEALED_EVALUATION: bool = true;
    type Batch = TableProbeSeal;
    type Pending<'a> = &'a mut TableProbeSeal;

    fn begin(batch: &mut TableProbeSeal, _: impl FnOnce() -> Input) -> Self::Pending<'_> {
        batch
    }
}

impl private::Sealed for TableProbeEmission {
    fn stage(markers: &mut &mut TableProbeSeal, branch: &'static Branch) {
        let slot = markers.markers.iter_mut().find(|slot| slot.is_none())
            .expect("registered table probe outcomes");
        *slot = Some(branch);
    }

    fn commit(_: &mut &mut TableProbeSeal, _: usize, _: private::Key) {
        unreachable!("table shader translation does not consume a device result")
    }
}

/// # Safety
/// The mask must be read from the private command slot after its successful
/// fence, with the exact probe shader that wrote to the slot. The compiler
/// source check limits this bridge to the table probe's native consumer.
#[doc(hidden)]
pub unsafe fn stage_table_probe_readback(
    schema: &TableProbeSeal,
    evaluation: &mut Evaluation<'_, On>,
    mask: u32,
    predicate: &str,
) {
    if mask >> schema.markers.len() != 0 {
        return;
    }
    for (bit, branch) in schema.markers.iter().enumerate() {
        if mask & (1 << bit) != 0 && let Some(branch) = branch && branch.predicate == predicate {
            <On as private::Sealed>::stage(&mut evaluation.pending, branch);
        }
    }
}

/// Compiler bridge. Only the adapters generated by the checked host registry may call it.
#[doc(hidden)]
#[inline]
#[track_caller]
pub fn __seal_stage<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    branch: usize,
    location: (&str, &str, u32, u32),
) {
    let branch = &BRANCHES[branch];
    branch.site.check(location, std::panic::Location::caller());
    P::stage(&mut evaluation.pending, branch);
}

#[doc(hidden)]
#[inline]
#[track_caller]
pub fn __seal_commit<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    consumption: usize,
    location: (&str, &str, u32, u32),
) {
    CONSUMPTIONS[consumption].check(location, std::panic::Location::caller());
    P::commit(&mut evaluation.pending, consumption, private::Key);
}

/// Evaluate and return the native expression once. The registered adapter projects its
/// actual typed value only in the compiled-in replay diagnostics specialization.
#[macro_export]
macro_rules! decide {
    ($policy:ty, $evaluation:expr, $branch:tt, $value:expr $(,)?) => {
        crate::__seal_sites::__seal_return!($policy, $evaluation, $branch, $value)
    };
}

/// At the registered production exit, publish the branches of the adopted decision.
#[macro_export]
macro_rules! consume_decision {
    ($policy:ty, $evaluation:expr, $point:tt, $value:expr $(,)?) => {
        crate::__seal_sites::__seal_consume!($policy, $evaluation, $point, $value)
    };
}
