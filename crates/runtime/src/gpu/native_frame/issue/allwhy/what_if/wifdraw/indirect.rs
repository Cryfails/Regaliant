//! The native resolver determines which command version to observe. The
//! private transfer supplies bytes to the report only, after its fence.
use super::super::super::writer_log::{Attribution, ReadVersion, Resource};
use super::super::super::WriterView;
use super::super::game_memory::Tally;
use super::{At, Blocker, DrawRule, Outcome, Provenance, RowKey, Scope, Visit};
use crate::gpu::native_frame::issue::seam::{BufRef, Recorder};
use crate::gpu::native_frame::resolve::ArgsJob;
use rdna::kernels::{self, DrawArgField};
use rdna::seal::{Evaluation, Occurrence, Run, WriterInput};
use std::ops::Range;

const SOURCE: &str = "AMD PAL palCmdBuffer.h DrawIndirectArgs and DrawIndexedIndirectArgs; rdna args_body";
const ORDINAL_SOURCE: &str = "AMD PAL PFP draw packet definitions and AGC private decoder";
const ORDINAL: RowKey<'static> = RowKey {
    family: "wifdraw",
    owner: "draw/survey.rs::what_if_indirect => rdna/kernels.rs::draw_argument_ordinal_selected",
    check: "draw.indirect.versioned_records",
    part: "u32 ordinal or half-open ordinal span",
    prerequisite: "resolver loop entry under selected count; independent of byte capture availability",
};

fn field_row(field: DrawArgField) -> (RowKey<'static>, &'static str) {
    let (owner, check, prerequisite, refusal) = match field {
        DrawArgField::Vertex => (
            "draw/survey.rs::visit_indirect_record => rdna/kernels.rs::draw_arg_zero",
            "draw.indirect.record_vertex_word", "firstVertex/vertexOffset is zero", crate::gpu::native_frame::draw::refusal::INDIRECT_BASE_VERTEX,
        ),
        DrawArgField::Instance => (
            "draw/survey.rs::visit_indirect_record => rdna/kernels.rs::draw_arg_zero",
            "draw.indirect.record_instance_word", "firstInstance is zero when no slot is named", crate::gpu::native_frame::draw::refusal::INDIRECT_START_INSTANCE,
        ),
        DrawArgField::IndexEnd => (
            "draw/survey.rs::visit_indirect_record => rdna/kernels.rs::draw_arg_index",
            "draw.indirect.record_index_end", "zero indexCount or 64-bit firstIndex+indexCount within index buffer",
            crate::gpu::native_frame::draw::refusal::INDIRECT_ARGS_PAST_INDEX_BUFFER,
        ),
    };
    (RowKey { family: "wifdraw", owner, check, part: "record ordinal or symbolic remainder", prerequisite }, refusal)
}

pub(super) struct WriterStop {
    pub(in crate::gpu::native_frame) name: &'static str,
    candidates: Vec<Blocker>,
    /// The bytes of the reads no executed command wrote (the game's own memory), whatever the refusal named.
    pub(in crate::gpu::native_frame) game: Tally,
}

impl WriterStop {
    fn unrecorded() -> Self {
        Self { name: "writer_unrecorded", candidates: Vec::new(), game: Tally::default() }
    }

    pub(super) fn report(self, visit: &mut Visit<'_>, rule: DrawRule, base: u64) {
        visit.scope.game_memory.add(Some(visit.at), &self.game);
        visit.named(rule, 0, Outcome::Unresolved(self.name), Some(base), self.name);
        if let Some(check) = visit.scope.checks.get_mut(&visit.at).and_then(|checks| checks.last_mut()) {
            check.blockers = self.candidates;
        }
    }
}

/// Holds exact byte intervals at the resolver's read prefix, including split
/// writes. The physical scatter writer cannot vouch for inherited image bytes.
pub(super) fn read_operands(
    view: &WriterView, run: Run, bytes: impl IntoIterator<Item = Range<u64>>,
) -> Result<Provenance, WriterStop> {
    let prefix = view.prefix().ok_or_else(WriterStop::unrecorded)?;
    let mut operands = Vec::new();
    let mut refused = None;
    let mut game = Tally::default();
    for bytes in bytes {
        let read = bytes.clone();
        let query = view.visit_attribution(bytes, ReadVersion::Ordered(Resource::Buffer), |piece| {
            game.piece(&read, &piece.bytes, &piece.result);
            match piece.result {
                Attribution::Known(owner, version) if piece.base.is_some_and(|base| base.origin.is_none()) => {
                    let fence_epoch = piece.base.and_then(|base| base.fence_epoch).expect("known writer has a completed fence");
                    operands.push(WriterInput {
                        writer: Occurrence { command: owner.at.cmd(), generation: version.frame, version: version.position },
                        bytes: piece.bytes, fence_epoch: fence_epoch as u64, run,
                    });
                }
                Attribution::Candidates { base, later } => {
                    let stop = refused.get_or_insert_with(WriterStop::unrecorded);
                    stop.name = "writer_ambiguous";
                    for producer in base.iter().chain(later) {
                        stop.candidates.push(Blocker {
                            source: "writer_ambiguous",
                            writer: producer.owner.map(|owner| owner.at.cmd()),
                            base: piece.bytes.start, len: piece.bytes.end - piece.bytes.start,
                            epoch: producer.version.position,
                        });
                    }
                }
                Attribution::Known(..) | Attribution::Unrecorded(_) => {
                    refused.get_or_insert_with(WriterStop::unrecorded);
                }
            }
        });
        if let Err(why) = query {
            return Err(WriterStop {
                name: if matches!(why, super::super::super::writer_log::Unrecorded::Budget) {
                    why.reason()
                } else {
                    "writer_unrecorded"
                },
                candidates: Vec::new(),
                game,
            });
        }
    }
    if let Some(mut stop) = refused {
        stop.game = game;
        return Err(stop);
    }
    if operands.is_empty() {
        return Err(WriterStop { game, ..WriterStop::unrecorded() });
    }
    Ok(Provenance::OrderedWriters { frame: prefix.frame(), read_position: prefix.read_position(), operands: operands.into() })
}

pub(in crate::gpu::native_frame) struct Sources {
    pub records: BufRef,
    pub count: Option<(u64, BufRef)>,
}

#[derive(Clone, Copy)]
struct CapturedRecord {
    ordinal: u32,
    base: u64,
    slot: usize,
}

pub(in crate::gpu::native_frame) struct Snapshot {
    at: At,
    job: ArgsJob,
    writers: WriterView,
    count: Option<(u64, usize)>,
    records: Vec<CapturedRecord>,
}

pub(in crate::gpu::native_frame) fn unavailable(visit: &mut Visit<'_>, address: u64) {
    let rule = DrawRule::new(ORDINAL.check, "-", ORDINAL_SOURCE);
    visit.check(rule, 0, Outcome::Unresolved("snapshot_recorder_unavailable"), Some(address));
}

pub(in crate::gpu::native_frame) fn record(
    visit: &mut Visit<'_>, recorder: &dyn Recorder, job: ArgsJob, sources: Sources, writers: WriterView,
) {
    let indexed = job.form == kernels::ARGS_FORM_INDEXED;
    let bytes = if indexed { 20 } else { 16 };
    let mut snap = Snapshot { at: visit.at, job, writers, count: None, records: Vec::new() };
    let rule = DrawRule::new(ORDINAL.check, "-", ORDINAL_SOURCE);
    if let Some((address, source)) = sources.count {
        match visit.scope.record_argument_transfer(source, recorder) {
            Ok(slot) => snap.count = Some((address, slot)),
            Err(why) => {
                visit.check(rule, 0, Outcome::Unresolved(why), Some(address));
                return;
            }
        }
    }
    for ordinal in 0..snap.job.count {
        let relative = u64::from(ordinal) * u64::from(snap.job.src_stride);
        let base = snap.job.guest + relative;
        let source = BufRef { offset: sources.records.offset + relative, len: bytes, ..sources.records };
        match visit.scope.record_argument_transfer(source, recorder) {
            Ok(slot) => snap.records.push(CapturedRecord { ordinal, base, slot }),
            Err(why) => {
                visit.indirect_records(ordinal, Some(snap.job.count), super::RecordExecution::Unknown, |visit| {
                    visit.check(rule, 0, Outcome::Unresolved(why), Some(base));
                });
                break;
            }
        }
    }
    if !snap.records.is_empty() {
        visit.scope.draw_snapshots.push(snap);
    }
}

impl Snapshot {
    /// The command the snapshot's finish still changes (its checks stay unfolded until then).
    pub(in crate::gpu::native_frame) fn at(&self) -> At { self.at }

    pub(in crate::gpu::native_frame) fn finish(self, scope: &mut Scope) {
        let Some(run) = scope.sealed_run else { return };
        let indexed = self.job.form == kernels::ARGS_FORM_INDEXED;
        let mut visit = Visit { at: self.at, scope };
        let ordinal_rule = DrawRule::new(ORDINAL.check, "-", ORDINAL_SOURCE);
        let count = if let Some((base, slot)) = self.count {
            let Some(words) = visit.scope.transfer.as_ref().and_then(|buf| buf.draw_words_after_fence(slot)) else {
                visit.check(ordinal_rule, 0, Outcome::Unresolved("snapshot_completion_missing"), Some(base));
                return;
            };
            let provenance = match read_operands(&self.writers, run, [base..base + 4]) {
                Ok(provenance) => provenance,
                Err(stop) => {
                    stop.report(&mut visit, ordinal_rule, base);
                    return;
                }
            };
            Some((words[0], provenance))
        } else {
            None
        };
        let selected = kernels::selected_draw_arguments(self.job.count, count.as_ref().map(|(word, _)| *word));
        for &record in &self.records {
            let chosen = if let Some((_, provenance)) = &count {
                // Every ordinal is compared with the same count word, so the
                // input is the count operand; the ordinal is the compared value.
                let mut evaluation = visit.resource_evaluation(
                    ORDINAL, "versioned_count", "ordinal_against_selected_count", provenance.clone(),
                    0, 0, ORDINAL.check,
                ).expect("sealed snapshot");
                kernels::admit_draw_argument_ordinal(&mut evaluation, record.ordinal, selected.count())
            } else {
                kernels::admit_draw_argument_ordinal(&mut Evaluation::off(), record.ordinal, selected.count())
            };
            let execution = if chosen { super::RecordExecution::Selected } else { super::RecordExecution::NotSelected };
            visit.indirect_records(record.ordinal, Some(record.ordinal + 1), execution, |visit| {
                visit.check(ordinal_rule, 0, Outcome::Exact(chosen), Some(u64::from(selected.count())));
                if !chosen { return; }
                let Some(words) = visit.scope.transfer.as_ref().and_then(|buf| buf.draw_words_after_fence(record.slot)) else {
                    visit.check(ordinal_rule, 0, Outcome::Unresolved("snapshot_completion_missing"), Some(record.base));
                    return;
                };
                self.report_fields(visit, run, indexed, record, words);
            });
        }
    }

    fn report_fields(&self, visit: &mut Visit<'_>, run: Run, indexed: bool, record: CapturedRecord, words: [u32; 5]) {
        for field in [DrawArgField::Vertex, DrawArgField::Instance, DrawArgField::IndexEnd] {
            let word_at = |i| {
                let base = record.base + 4 * i;
                base..base + 4
            };
            let mut spans = [const { None }; 2];
            let word = match field {
                DrawArgField::Vertex => if indexed { 3 } else { 2 },
                DrawArgField::Instance if self.job.flags & kernels::ARGS_ZERO_INSTANCE != 0 => if indexed { 4 } else { 3 },
                DrawArgField::IndexEnd if indexed => {
                    spans[1] = Some(word_at(2));
                    0
                }
                _ => continue,
            };
            spans[0] = Some(word_at(word as u64));
            let (row, refusal) = field_row(field);
            let rule = DrawRule::new(row.check, refusal, SOURCE);
            let provenance = match read_operands(&self.writers, run, spans.into_iter().flatten()) {
                Ok(provenance) => provenance,
                Err(stop) => {
                    stop.report(visit, rule, record.base + 4 * word as u64);
                    continue;
                }
            };
            // The class is the operand's own domain class: zero or not for a
            // word, and the three positions of the index span for the end.
            let class = match field {
                DrawArgField::IndexEnd => match (words[0], u64::from(words[2]) + u64::from(words[0]) > u64::from(self.job.index_elems)) {
                    (0, _) => "zero_index_count",
                    (_, false) => "within_index_limit",
                    (_, true) => "past_index_limit",
                },
                _ => if words[word] == 0 { "zero_word" } else { "nonzero_word" },
            };
            let mut evaluation = visit.resource_evaluation(
                row, "versioned_argument", class, provenance,
                u64::from(record.ordinal), 0, row.check,
            ).expect("sealed snapshot");
            let witness = match field {
                DrawArgField::IndexEnd => kernels::evaluate_draw_arg_index(&mut evaluation, words[2], words[0], self.job.index_elems),
                _ => kernels::evaluate_draw_arg_word(&mut evaluation, field, true, words[word]),
            };
            drop(evaluation);
            visit.named(rule, 0, Outcome::DrawTainted { pass: witness.passed(), evidence: "versioned_indirect_argument" },
                Some(u64::from(words[word])), if witness.passed() { "-" } else { refusal });
        }
    }
}

/// A real recorder holding one definite CP write by command 1 over 64 bytes of
/// guest memory at the base address, read by a command after it. The closure
/// receives the held view and the reader position; the device buffer is freed after.
#[cfg(test)]
pub(in crate::gpu::native_frame) fn with_fixture_view<R>(f: impl FnOnce(&WriterView, At) -> R) -> R {
    let _stream = crate::gpu::native_frame::bindless::one_stream();
    with_fixture_view_held(f)
}

/// The same fixture for a caller that already holds the device stream (the table capture does).
#[cfg(test)]
pub(in crate::gpu::native_frame) fn with_fixture_view_held<R>(f: impl FnOnce(&WriterView, At) -> R) -> R {
    use super::super::super::writer_log::{Predication, Strength, WriterFence, WriterFences, WriterOwner};
    use super::super::super::{CollectWithWhatIf, ReplayDiagnostics};
    use crate::gpu::native_frame::{compute::GuestRange, bindless, issue::{arena::Written, barrier::VkRecorder, seam::Unrun}};
    use crate::gpu::native_frame::prtpics::policy::Off as PicturesOff;
    use ash::vk;
    use std::sync::Arc;

    const BASE: u64 = crate::mem::GUEST_BASE;
    const READER: At = At { queue: 0, submit: 0, seq: 3, packet: 0x40 };
    crate::gpu::vk::init().expect("device for the executed-write fixture");
    let device = crate::gpu::vk::ctx();
    let usage = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
    let (buffer, memory) = device.device_buffer(64, usage).unwrap();
    let mut rec = VkRecorder::<PicturesOff, WriterFences>::with_writer_fences(Vec::new(), Arc::new(Written::default())).unwrap();
    let mut frame = CollectWithWhatIf::start(&Default::default(), 0);
    rec.writer_fence.attach(CollectWithWhatIf::collecting(&mut frame));
    let unrun = Unrun::default();
    let owner = Some(WriterOwner { at: At { seq: 1, ..READER }, opcode: crate::hle::libs::agc_cmd::op::WRITE_DATA });
    rec.writer_fence.command(owner, Predication::Unconditional, &unrun);
    rec.cp_write(BufRef { buffer, offset: 0, len: 64 }, &[0x1234_5678; 16]).unwrap();
    rec.writer_fence.recorded(Some(&unrun)).unwrap()
        .buffer(GuestRange { base: BASE, len: 64 }, Strength::Definite, None);
    rec.writer_fence.command(None, Predication::Unconditional, &unrun);
    let view = rec.writer_fence.read_view(&unrun).unwrap();
    // A producer is known only once its fence has completed.
    rec.submit_wait().unwrap();
    let result = f(&view, READER);
    drop(rec);
    unsafe {
        device.device.destroy_buffer(buffer, None);
        device.device.free_memory(memory, None);
    }
    result
}

#[cfg(test)]
pub(super) fn draw_indirect_versioned_fixtures() -> Vec<rdna::seal::WitnessBatch> {
    use super::super::super::writer_log::{Predication, Strength, WriterFence, WriterFences, WriterOwner};
    use super::super::super::{CollectWithWhatIf, ReplayDiagnostics};
    use crate::gpu::native_frame::{compute::GuestRange, bindless, issue::{arena::Written, barrier::VkRecorder, seam::Unrun}};
    use crate::gpu::native_frame::prtpics::policy::Off as PicturesOff;
    use ash::vk;
    use std::sync::Arc;
    use rdna::seal::Outcome::{Fail, Pass};

    const BASE: u64 = crate::mem::GUEST_BASE;
    const READER: At = At { queue: 0, submit: 0, seq: 3, packet: 0x40 };
    let _stream = bindless::one_stream();
    crate::gpu::vk::init().expect("device for versioned draw argument capture");
    let device = crate::gpu::vk::ctx();
    let usage = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
    let mut batches = Vec::new();
    let mut expected = Vec::new();
    for (case, (words, pass, later)) in [
        ([0, 1, u32::MAX, 0, 0], true, None),
        ([2, 1, 3, 0, 0], true, None),
        ([2, 1, u32::MAX, 7, 9], false, None),
        ([2, 1, 3, 0, 0], true, Some(Strength::May)),
    ].into_iter().enumerate() {
        let (buffer, memory) = device.device_buffer(44, usage).unwrap();
        let records = BufRef { buffer, offset: 0, len: 40 };
        let count = BufRef { buffer, offset: 40, len: 4 };
        let mut rec = VkRecorder::<PicturesOff, WriterFences>::with_writer_fences(Vec::new(), Arc::new(Written::default())).unwrap();
        let mut frame = CollectWithWhatIf::start(&Default::default(), 0);
        rec.writer_fence.attach(CollectWithWhatIf::collecting(&mut frame));
        let unrun = Unrun::default();
        let owner = |seq| Some(WriterOwner { at: At { seq, ..READER }, opcode: crate::hle::libs::agc_cmd::op::WRITE_DATA });
        rec.writer_fence.command(owner(1), Predication::Unconditional, &unrun);
        let mut payload = [0; 11];
        payload[..5].copy_from_slice(&words);
        // The second record would refuse all its fields if the count selected it.
        payload[5..10].copy_from_slice(&[2, 1, u32::MAX, 7, 9]);
        payload[10] = 1;
        rec.cp_write(BufRef { len: 44, ..records }, &payload).unwrap();
        rec.writer_fence.recorded(Some(&unrun)).unwrap()
            .buffer(GuestRange { base: BASE, len: 44 }, Strength::Definite, None);
        if let Some(strength) = later {
            rec.writer_fence.command(owner(2), Predication::Unproved, &unrun);
            rec.cp_write(BufRef { offset: 12, len: 4, ..records }, &[words[3]]).unwrap();
            rec.writer_fence.recorded(Some(&unrun)).unwrap()
                .buffer(GuestRange { base: BASE + 12, len: 4 }, strength, None);
        }
        rec.writer_fence.command(None, Predication::Unconditional, &unrun);
        let writers = rec.writer_fence.read_view(&unrun).unwrap();
        let held = writers.clone();
        let mut scope = Scope::seal_fixture();
        let mut visit = Visit { at: READER, scope: &mut scope };
        let job = ArgsJob {
            // The private copy binds the same source ranges as the argument job.
            src: 0, guest: BASE, form: kernels::ARGS_FORM_INDEXED,
            count: 2, flags: kernels::ARGS_ZERO_VERTEX | kernels::ARGS_ZERO_INSTANCE | kernels::ARGS_COUNT_WORD,
            src_stride: 20, dst_stride: 20, index_elems: 5, count_src: 0, count_dst: 0, tail_dst: 0, empty_last: 0,
            limits: [0; 3], local: [1; 3],
        };
        record(&mut visit, &rec, job, Sources { records, count: Some((BASE + 40, count)) }, writers);
        // A later overwrite must not supply any of the earlier read's fields.
        rec.writer_fence.command(owner(4), Predication::Unconditional, &unrun);
        rec.cp_fill(records, 0xdeadbeef).unwrap();
        rec.writer_fence.recorded(Some(&unrun)).unwrap()
            .buffer(GuestRange { base: BASE, len: 40 }, Strength::Definite, None);
        rec.submit_wait().unwrap();
        scope.fence();
        let batch = scope.take_sealed();
        let fields = batch.events().filter(|(_, _, input)| input.row != ORDINAL).collect::<Vec<_>>();
        assert_eq!(fields.len(), if later.is_some() { 2 } else { 3 });
        for (event, _, input) in fields {
            assert_eq!(event.outcome(), if pass { Pass } else { Fail });
            assert_eq!(input.occurrence.generation, 0);
            let Provenance::OrderedWriters { operands, .. } = &input.provenance else { panic!("ordered provenance required") };
            assert!(operands.iter().all(|p| p.writer.command == 1));
        }
        let ordinals = batch.events().filter(|(_, _, input)| input.row == ORDINAL)
            .map(|(event, _, _)| event.outcome()).collect::<Vec<_>>();
        assert_eq!(ordinals, [Pass, Fail]);
        if later.is_none() {
            expected_inputs(&held, READER, words, 5, &mut expected);
        }
        if later.is_some() {
            let outcome = super::test_checks(&scope, READER, "draw.indirect.record_vertex_word");
            assert!(outcome.iter().any(|(_, outcome, _)| *outcome == Outcome::Unresolved("writer_ambiguous")));
        }
        let Err(stop) = read_operands(&held, Run::Fixture, [BASE + 44..BASE + 48]) else { panic!("outside read was attributed") };
        assert_eq!(stop.name, "writer_unrecorded");
        drop(rec);
        unsafe {
            device.device.destroy_buffer(buffer, None);
            device.device.free_memory(memory, None);
        }
        batches.push(batch);
    }
    // For every u32 ordinal and selected count, unsigned comparison yields
    // exactly one of these two intervals. At zero the inside interval is empty.
    let mut scope = Scope::seal_fixture();
    let mut visit = Visit { at: READER, scope: &mut scope };
    for count in [0u32, 1, 2, u32::MAX] {
        for ordinal in [0, count.saturating_sub(1), count, u32::MAX] {
            let inside = ordinal < count;
            let class = if inside { "inside" } else { "outside" };
            let mut evaluation = visit.evaluation(ORDINAL, "ordinal_partition", class, Provenance::Varied {
                domain: "unsigned 32-bit ordinals compared to the selected argument count",
                representative: class, preserved: "native unsigned count and loop ordering",
            }, 0, ORDINAL.check).unwrap();
            assert_eq!(kernels::admit_draw_argument_ordinal(&mut evaluation, ordinal, count), inside);
        }
    }
    batches.push(scope.take_sealed());
    super::push_unit_expected(expected);
    batches
}

/// The T instances the audit requires for the fixture's first read. The
/// owner is the fixture's own CP write of command 1 over one 44-byte span.
#[cfg(test)]
fn expected_inputs(view: &WriterView, at: At, words: [u32; 5], index_elems: u64, out: &mut Vec<rdna::seal::Input>) {
    const BASE: u64 = crate::mem::GUEST_BASE;
    let prefix = view.prefix().expect("fixture prefix");
    let operand = |bytes: Range<u64>| {
        let mut found = None;
        view.visit_attribution(bytes.clone(), ReadVersion::Ordered(Resource::Buffer), |piece| {
            let Attribution::Known(owner, version) = piece.result else { panic!("fixture span has one definite writer") };
            assert_eq!(owner.at.cmd(), 1);
            found = Some(WriterInput {
                writer: Occurrence { command: owner.at.cmd(), generation: version.frame, version: version.position },
                bytes: piece.bytes, fence_epoch: piece.base.and_then(|base| base.fence_epoch).unwrap() as u64, run: Run::Fixture,
            });
        }).unwrap();
        found.expect("one piece")
    };
    let read = |operands: Vec<Range<u64>>| Provenance::OrderedWriters {
        frame: prefix.frame(), read_position: prefix.read_position(),
        operands: operands.into_iter().map(operand).collect::<Vec<_>>().into(),
    };
    let mut push = |row: RowKey<'static>, scenario, class, provenance| {
        // One instance per class is required; later cases only add events.
        if out.iter().any(|held| held.row == row && held.class == class) { return; }
        out.push(rdna::seal::Input {
            row, scenario, class, occurrence: Occurrence { command: at.cmd(), version: at.seq, generation: 0 },
            run: Run::Fixture, provenance, device_offer: 0, specialization: row.check,
        });
    };
    push(ORDINAL, "versioned_count", "ordinal_against_selected_count", read(vec![BASE + 40..BASE + 44]));
    let zero = |word: u32| if word == 0 { "zero_word" } else { "nonzero_word" };
    let end = if words[0] == 0 { "zero_index_count" }
        else if u64::from(words[2]) + u64::from(words[0]) <= index_elems { "within_index_limit" } else { "past_index_limit" };
    for (field, class, spans) in [
        (DrawArgField::Vertex, zero(words[3]), vec![BASE + 12..BASE + 16]),
        (DrawArgField::Instance, zero(words[4]), vec![BASE + 16..BASE + 20]),
        (DrawArgField::IndexEnd, end, vec![BASE..BASE + 4, BASE + 8..BASE + 12]),
    ] {
        let (row, _) = field_row(field);
        push(row, "versioned_argument", class, read(spans));
    }
}
