//! Unit fixtures for draw.native.clean_inputs and draw.refused_writer_set (piece fixm3b1b). Each case drives the
//! production decision (the draw itself through `draw_what_if`, or the ledger's writer-range decision) with the
//! command's held executed-write view in its scope and legal books, and records the exact T input the decision
//! was made on, so the shared audit can match it. Each also runs without the view: the native result is unchanged
//! and no witness is made.
use super::*;
use crate::gpu::native_frame::issue::allwhy::{CollectWithWhatIf, ReplayDiagnostics, WriterView};
use crate::gpu::native_frame::issue::allwhy::writer_log::{
    Attribution, Extent, Predication, ReadVersion, Resource, Strength, WriterFence, WriterOwner,
};
use crate::gpu::native_frame::issue::allwhy::what_if::wifdraw::{attach_t, writer_set_t};
use crate::gpu::native_frame::issue::seam::fakes::WriterRecorder;
use rdna::seal::{Input, Occurrence, Provenance, Run, WitnessBatch, WriterInput};

/// `writer_recorder_for` and `executed_view` publish their definite write as this command.
const WRITER: At = At { queue: 2, submit: 1, seq: 1, packet: 0 };
/// An earlier command of the frame that was refused and noted the read's bytes.
const REFUSED: At = At { queue: 1, submit: 1, seq: 0, packet: 0x1000 };

fn draw_held(rig: &mut NativeRig, regs: &Regs, view: Option<&WriterView>, scope: &mut Scope) -> Verdict {
    let command = CommandCtx {
        queue: AT.queue, submit: AT.submit, seq: AT.seq, at: AT.packet, opcode: op::DRAW_INDEX_AUTO,
        payload: AUTO, regs, index_base: 0, index_count: 0, draw_indirect_base: 0,
        dispatch_indirect_base: 0, bases_unknown: 0, num_instances: 1, num_instances_set: true,
        predicated: false, instance_ids: None,
    };
    rig.unrun.cmd = AT.cmd();
    rig.unrun.run_all = true;
    rig.imgs.set_command(AT.cmd());
    let mut cx = Ctx::replay(
        Io { arena: &rig.arena, rec: &mut rig.rec, holes: &mut rig.holes },
        &mut rig.imgs, &rig.shaders, &mut rig.unrun,
    );
    scope.attachment_writers = view.cloned();
    let verdict = rig.lane.draw_what_if(&AT, &command, &mut cx, &mut allwhy::Evidence::default(), scope);
    scope.attachment_writers = None;
    verdict
}

fn clean_events(scope: &Scope) -> Vec<(&'static str, Input)> {
    scope.sealed.events().filter(|(_, _, input)| input.row == attach_t::CLEAN_INPUTS)
        .map(|(witness, _, input)| (witness.branch(), input.clone())).collect()
}

/// The fixed resolve reads its source's cells as a LOAD. Clean: the source was cleared and nothing tainted the
/// draw. Tainted: an unrecorded refused writer cut the source's coverage, so the run-all draw runs with the
/// COLOR_LOAD_UNPROVEN reason. Both on the one known producer of the source cell.
pub(crate) fn clean_inputs_writers() -> (WitnessBatch, Vec<Input>) {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    crate::gpu::native_pass::direct::device::enable_tool();
    crate::gpu::vk::init().expect("native draw seal fixtures require Vulkan");
    crate::hle::kernel::time::init_fixture_once(1_000_000_000);
    let regs = resolve_regs();
    let pair = targets::decode_resolve(&regs).unwrap();
    let area = (0, 0, pair.source.width, pair.source.height);
    let mut rig = NativeRig::new();
    let src = rig.bind_color(&regs, 0);
    rig.bind_color(&regs, 1);
    rig.clear(src, area, pair.samples);
    let (recorder, view) = crate::gpu::native_frame::images::fixm3b1b_attachment_view(&rig.imgs, &src);
    let writer = attach_t::attachment_writer(&view, &rig.imgs.attachment_cells(&src, (0, 1)), &mut Default::default()).expect("one known producer");
    let Provenance::OrderedImageWriter { writer: occurrence, .. } = &writer.provenance else { panic!("image producer") };
    assert_eq!(occurrence.command, WRITER.cmd(), "the fixture's own definite write");
    let expected = Input {
        row: attach_t::CLEAN_INPUTS, scenario: attach_t::ATTACHMENT_SCENARIO, class: attach_t::ATTACHMENT_CLASS,
        occurrence: Occurrence { command: AT.cmd(), version: AT.seq, generation: writer.generation },
        run: Run::Fixture, provenance: writer.provenance.clone(), device_offer: 0, specialization: "draw_clean_inputs",
    };
    let mut scope = Scope::seal_fixture();

    for tainted in [false, true] {
        if tainted {
            rig.imgs.refuse_color_area(src.base, 0, (0, 1), area);
        }
        rig.unrun = Unrun::default();
        let before = clean_events(&scope).len();
        assert_eq!(draw_held(&mut rig, &regs, Some(&view), &mut scope), Verdict::Done);
        let branch = if tainted { "draw.native.clean_inputs.tainted" } else { "draw.native.clean_inputs.clean" };
        assert_eq!(clean_events(&scope)[before..], [(branch, expected.clone())]);
        assert_eq!(rig.unrun.taint.is_tainted(AT.cmd()), tainted);
        // Must change nothing: without the view the same verdict and the same taint book, and no witness.
        rig.unrun = Unrun::default();
        assert_eq!(draw_held(&mut rig, &regs, None, &mut scope), Verdict::Done);
        assert_eq!(clean_events(&scope).len(), before + 1);
        assert_eq!(rig.unrun.taint.is_tainted(AT.cmd()), tainted);
    }
    rig.finish();
    drop(recorder);
    (scope.take_sealed(), vec![expected])
}

/// A frame's executed-write view at the reader: one executed definite write over `range` by `WRITER`, a later
/// write of `later` strength over it when asked, and, when `refused`, an earlier refused command's note of the
/// same bytes, imported under its own command as the scheduler drains the ledger.
fn writer_view(range: GuestRange, later: Option<Strength>, refused: bool) -> (WriterRecorder, Unrun, WriterView) {
    let mut frame = CollectWithWhatIf::start(&Default::default(), 0);
    let mut recorder = WriterRecorder::default();
    let mut unrun = Unrun::default();
    recorder.0.attach(CollectWithWhatIf::collecting(&mut frame));
    let mut publish = |unrun: &Unrun, at: At, strength| {
        recorder.0.command(Some(WriterOwner { at, opcode: 0x37 }), Predication::Unconditional, unrun);
        recorder.0.recorded(Some(unrun)).unwrap().push(Extent::exact(range).unwrap(), strength, Resource::Buffer, None);
    };
    publish(&unrun, WRITER, Strength::Definite);
    if let Some(strength) = later {
        publish(&unrun, At { queue: 1, submit: 1, seq: 2, packet: 0 }, strength);
    }
    if refused {
        recorder.0.command(Some(WriterOwner { at: REFUSED, opcode: 0x37 }), Predication::Unconditional, &unrun);
        unrun.cmd = REFUSED.cmd();
        unrun.note(range);
        drop(recorder.0.recorded(Some(&unrun)));
    }
    recorder.0.finish(true);
    let view = recorder.0.read_view(&unrun).expect("active WhatIf index");
    unrun.cmd = AT.cmd();
    (recorder, unrun, view)
}

/// The T input the audit requires, built from the view's own pieces and the fixture's owners.
fn refused_set_expected(view: &WriterView, range: GuestRange, refused: bool) -> Input {
    let prefix = view.prefix().expect("fixture prefix");
    let mut operands = Vec::new();
    view.visit_attribution(range.base..range.base + range.len, ReadVersion::Ordered(Resource::Buffer), |piece| {
        let operand = |at: At, version: crate::gpu::native_frame::issue::allwhy::writer_log::WriteVersion| WriterInput {
            writer: Occurrence { command: at.cmd(), version: version.position, generation: version.frame },
            bytes: piece.bytes.clone(), fence_epoch: version.frame, run: Run::Fixture,
        };
        let Attribution::Known(owner, version) = piece.result else { panic!("one definite executed writer") };
        assert_eq!(owner.at, WRITER);
        if refused {
            assert_eq!(piece.refused.len(), 1);
            let note = piece.refused[0];
            assert_eq!(note.owner.map(|owner| owner.at), Some(REFUSED));
            operands.push(operand(REFUSED, note.version));
        } else {
            assert!(piece.refused.is_empty());
            operands.push(operand(WRITER, version));
        }
    }).unwrap();
    Input {
        row: writer_set_t::REFUSED_WRITER_SET, scenario: writer_set_t::SCENARIO,
        class: if refused { writer_set_t::REFUSED_CLASS } else { writer_set_t::EXECUTED_CLASS },
        occurrence: Occurrence { command: AT.cmd(), version: AT.seq, generation: 0 },
        run: Run::Fixture,
        provenance: Provenance::OrderedWriters { frame: prefix.frame(), read_position: prefix.read_position(), operands: operands.into() },
        device_offer: 0, specialization: "ordered_guest_writer",
    }
}

fn set_events(scope: &Scope) -> Vec<(&'static str, Input)> {
    scope.sealed.events().filter(|(_, _, input)| input.row == writer_set_t::REFUSED_WRITER_SET)
        .map(|(witness, _, input)| (witness.branch(), input.clone())).collect()
}

/// One shader-buffer read through the ledger's writer-range decision, with `view` held for the command.
fn read(unrun: &mut Unrun, range: GuestRange, view: Option<&WriterView>, scope: &mut Scope) -> bool {
    scope.attachment_writers = view.cloned();
    let mut visit = DrawVisit { at: AT, scope };
    let book = UnrunBook::replay(unrun);
    let blocked = writer_range_decision::<true, false>(
        WriterRangeBook::Ordered(book.book().unwrap()), WriterRead::ShaderBuffer, range,
        Some((&mut visit, DecisionForm::Exact, None)),
    );
    visit.scope.attachment_writers = None;
    blocked
}

/// Pass: only an executed producer over the read, so no refused writer is in its set. Fail: an earlier refused
/// command noted the same bytes, so the ledger blocks the read and the log names that refused writer and its
/// bytes. A later MAY write (ambiguous) or no view makes no witness and changes nothing.
pub(crate) fn refused_writer_set() -> (WitnessBatch, Vec<Input>) {
    let range = GuestRange { base: 0x10_0400, len: 64 };
    let mut scope = Scope::seal_fixture();
    let mut expected = Vec::new();
    for refused in [false, true] {
        let (recorder, mut unrun, view) = writer_view(range, None, refused);
        let want = refused_set_expected(&view, range, refused);
        let branch = if refused { "draw.writer.range.blocked" } else { "draw.writer.range.readable" };
        assert_eq!(read(&mut unrun, range, Some(&view), &mut scope), refused);
        assert_eq!(set_events(&scope).last(), Some(&(branch, want.clone())));
        let count = set_events(&scope).len();
        assert_eq!(read(&mut unrun, range, None, &mut scope), refused);
        assert_eq!(set_events(&scope).len(), count, "no view, no witness");
        let (_later, mut ambiguous_book, ambiguous) = writer_view(range, Some(Strength::May), false);
        assert!(writer_set_t::refused_set_input(&ambiguous, range, AT, Run::Fixture) == Err("writer_ambiguous"));
        assert!(!read(&mut ambiguous_book, range, Some(&ambiguous), &mut scope));
        assert_eq!(set_events(&scope).len(), count, "an ambiguous producer is the named refusal");
        expected.push(want);
        drop(recorder);
    }
    (scope.take_sealed(), expected)
}

#[test]
fn fixm3b1b_clean_inputs_writers() {
    // The process's one Vulkan device is made by the first test that calls `vk::init`: a plain device when that test did not ask for the
    // shader-object device first (`direct::device::enable_tool`), and `VkDraw::new` then refuses. A test that needs the shader-object
    // device runs in a child process of its own (`test_state::isolated`), where it asks first.
    if !crate::mem::test_state::isolated(concat!(module_path!(), "::fixm3b1b_clean_inputs_writers")) {
        return;
    }
    let (batch, expected) = clean_inputs_writers();
    let branches: BTreeSet<_> = batch.events().filter(|(_, _, input)| input.row == attach_t::CLEAN_INPUTS)
        .map(|(witness, _, input)| {
            assert_eq!(input, &expected[0]);
            witness.branch()
        }).collect();
    assert_eq!(branches.len(), 2, "{branches:?}");
}

#[test]
fn fixm3b1b_refused_writer_set() {
    let (batch, expected) = refused_writer_set();
    let seen: Vec<_> = batch.events().filter(|(_, _, input)| input.row == writer_set_t::REFUSED_WRITER_SET)
        .map(|(witness, _, input)| (witness.branch(), input.class)).collect();
    assert_eq!(seen, [("draw.writer.range.readable", writer_set_t::EXECUTED_CLASS), ("draw.writer.range.blocked", writer_set_t::REFUSED_CLASS)]);
    assert_eq!(expected.len(), 2);
}

// ---------------------------------------------------------------------------------------------
// fixm4mem: the refused writer set of one read is bounded (one operand per writer and contiguous run).
// ---------------------------------------------------------------------------------------------

/// An executed definite write over `range` and `count` refused commands (`At { queue: 1, seq: first + k }`), each noting
/// `notes(k)` inside it.
fn many_refused_view(range: GuestRange, first: u64, count: u64, notes: impl Fn(u64) -> Vec<GuestRange>) -> (WriterRecorder, Unrun, WriterView) {
    let mut frame = CollectWithWhatIf::start(&Default::default(), 0);
    let mut recorder = WriterRecorder::default();
    let mut unrun = Unrun::default();
    recorder.0.attach(CollectWithWhatIf::collecting(&mut frame));
    recorder.0.command(Some(WriterOwner { at: WRITER, opcode: 0x37 }), Predication::Unconditional, &unrun);
    recorder.0.recorded(Some(&unrun)).unwrap().push(Extent::exact(range).unwrap(), Strength::Definite, Resource::Buffer, None);
    for k in 0..count {
        let at = At { queue: 1, submit: 1, seq: first + k, packet: 0x1000 + k };
        recorder.0.command(Some(WriterOwner { at, opcode: 0x37 }), Predication::Unconditional, &unrun);
        unrun.cmd = at.cmd();
        for note in notes(k) {
            unrun.note(note);
        }
        drop(recorder.0.recorded(Some(&unrun)));
    }
    recorder.0.finish(true);
    let view = recorder.0.read_view(&unrun).expect("active WhatIf index");
    unrun.cmd = AT.cmd();
    (recorder, unrun, view)
}

fn operands_of(input: &Input) -> &[WriterInput] {
    let Provenance::OrderedWriters { operands, .. } = &input.provenance else { panic!("ordered writers") };
    operands
}

fn named_count(scope: &Scope, name: &str) -> usize {
    crate::gpu::native_frame::issue::allwhy::what_if::wifdraw::test_named_refusals(scope, AT, name)
}

/// 2000 refused commands note staggered overlapping ranges under one read: one operand per writer (each writer's bytes are
/// one run, clipped to what it noted), not one per piece and note; past the cap the named overflow, in the draw's report.
#[test]
fn fixm4mem_refused_set_is_one_operand_per_writer_run() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let range = GuestRange { base: 0x10_0000, len: 4096 };
    let note = |k: u64| GuestRange { base: 0x10_0000 + (k * 8) % 3584, len: 512 };
    let (_recorder, mut unrun, view) = many_refused_view(range, 100, 2000, |k| vec![note(k)]);
    let input = writer_set_t::refused_set_input_capped(&view, range, AT, Run::Fixture, 4096).expect("under the cap");
    assert_eq!(input.class, writer_set_t::REFUSED_CLASS);
    let operands = operands_of(&input);
    // Distinct (writer, run) count: every writer is one contiguous run.
    assert_eq!(operands.len(), 2000);
    for k in 0..2000u64 {
        let at = At { queue: 1, submit: 1, seq: 100 + k, packet: 0 };
        let mine: Vec<_> = operands.iter().filter(|operand| operand.writer.command == at.cmd()).collect();
        assert_eq!(mine.len(), 1);
        assert_eq!(mine[0].bytes, note(k).base..note(k).base + 512, "no byte over-claimed or left out");
    }
    // Past the cap: the named refusal, never a cut-short list.
    assert!(writer_set_t::refused_set_input_capped(&view, range, AT, Run::Fixture, 1999) == Err(writer_set_t::OVERFLOW));
    assert!(writer_set_t::refused_set_input_capped(&view, range, AT, Run::Fixture, 2000).is_ok());
    assert!(writer_set_t::refused_set_input(&view, range, AT, Run::Fixture) == Err(writer_set_t::OVERFLOW), "2000 > the production cap");
    // The decision reports the overflow as a named line and makes no witness; the verdict is the ledger's alone.
    let mut scope = Scope::seal_fixture();
    assert!(read(&mut unrun, range, Some(&view), &mut scope));
    assert_eq!(named_count(&scope, writer_set_t::OVERFLOW), 1);
    assert!(set_events(&scope).is_empty());
    // No view: nothing new runs.
    let mut quiet = Scope::seal_fixture();
    assert!(read(&mut unrun, range, None, &mut quiet));
    assert_eq!(named_count(&quiet, writer_set_t::OVERFLOW), 0);
}

/// One writer whose bytes over the read are two runs gives two operands; touching pieces of one writer are one run.
#[test]
fn fixm4mem_refused_set_runs_of_one_writer() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let range = GuestRange { base: 0x20_0000, len: 256 };
    // Command 0 notes the first 64 bytes, command 1 the middle 64 (splitting command 0's neighbour pieces), command 2 notes
    // 0..128 whole: its pieces are cut at command 0's and command 1's edges yet it is one run.
    let notes = |k: u64| match k {
        0 => vec![GuestRange { base: 0x20_0000, len: 64 }],
        1 => vec![GuestRange { base: 0x20_0040, len: 64 }],
        _ => vec![GuestRange { base: 0x20_0000, len: 128 }],
    };
    let (_recorder, _unrun, view) = many_refused_view(range, 100, 3, notes);
    let input = writer_set_t::refused_set_input(&view, range, AT, Run::Fixture).unwrap();
    let mut seen: Vec<_> = operands_of(&input).iter().map(|operand| (operand.writer.command, operand.bytes.clone())).collect();
    seen.sort_by_key(|(command, bytes)| (*command, bytes.start));
    let command = |k: u64| At { queue: 1, submit: 1, seq: 100 + k, packet: 0 }.cmd();
    assert_eq!(seen, [(command(0), 0x20_0000..0x20_0040), (command(1), 0x20_0040..0x20_0080), (command(2), 0x20_0000..0x20_0080)]);
}

/// What the operands of a read were before the bound: one per piece and refused note, oldest first.
fn unbounded_operands(view: &WriterView, range: GuestRange) -> Vec<WriterInput> {
    let mut operands = Vec::new();
    view.visit_attribution(range.base..range.base + range.len, ReadVersion::Ordered(Resource::Buffer), |piece| {
        for note in piece.refused {
            let (owner, version) = (note.owner.unwrap(), note.version);
            operands.push(WriterInput {
                writer: Occurrence { command: owner.at.cmd(), version: version.position, generation: version.frame },
                bytes: piece.bytes.clone(), fence_epoch: version.frame, run: Run::Fixture,
            });
        }
    }).unwrap();
    operands
}

/// Must change nothing: a small read with two refused writers gives the operands, and the report line, it gave before.
#[test]
fn fixm4mem_small_read_is_unchanged() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let range = GuestRange { base: 0x30_0000, len: 64 };
    for halves in [false, true] {
        let notes = |k: u64| if halves {
            vec![GuestRange { base: 0x30_0000 + 32 * k, len: 32 }]
        } else {
            vec![range]
        };
        let (_recorder, _unrun, view) = many_refused_view(range, 100, 2, notes);
        let input = writer_set_t::refused_set_input(&view, range, AT, Run::Fixture).unwrap();
        let before = unbounded_operands(&view, range);
        assert_eq!(before.len(), 2);
        assert_eq!(operands_of(&input), &before[..]);
        let prefix = view.prefix().unwrap();
        assert_eq!(
            format!("{:?}", input.provenance),
            format!("OrderedWriters {{ frame: {}, read_position: {}, operands: {:?} }}", prefix.frame(), prefix.read_position(), before),
        );
    }
}

/// The attribution refusals of the log are named lines of the draw's report too (no witness, the ledger's verdict unchanged).
#[test]
fn fixm4mem_attribution_refusal_is_named() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let range = GuestRange { base: 0x10_0400, len: 64 };
    let (_later, mut book, ambiguous) = writer_view(range, Some(Strength::May), false);
    let mut scope = Scope::seal_fixture();
    assert!(!read(&mut book, range, Some(&ambiguous), &mut scope));
    assert_eq!(named_count(&scope, "writer_ambiguous"), 1);
    assert!(set_events(&scope).is_empty());
    let mut quiet = Scope::seal_fixture();
    assert!(!read(&mut book, range, None, &mut quiet));
    assert_eq!(named_count(&quiet, "writer_ambiguous"), 0);
}

/// The seal events written through the report spool are the events written into one String, in the same order, and the text
/// held in memory stays under a chunk plus one event line. Since fixm4mem2 a key keeps at most SEAL_EVENT_SAMPLES lines, so
/// 6,000 rounds of the fixture stay under one chunk (fixm4mem3: the bound the per-command fold relies on).
#[test]
fn fixm4mem_spilled_events_equal_in_memory_events() {
    use crate::seal_audit::{replay, spill::{Spill, SPILL_CHUNK}};
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let (batch, _) = refused_writer_set();
    let registry = replay::registry().unwrap();
    let rounds = 6000;
    let mut whole = String::from("# WHATIF v1 head\n");
    let mut audit = replay::Frame::new(registry, &[]);
    for _ in 0..rounds {
        audit.batch("native_command", &batch, |_| None, &mut whole);
    }
    assert!(whole.len() < SPILL_CHUNK, "capped event lines stay under a chunk: {}", whole.len());
    assert!(whole.contains("seal_event=") && !whole.contains("seal_event_summary"), "{whole}");
    let path = std::env::temp_dir().join(format!("fixm4mem-events-{}.txt", std::process::id()));
    let mut spill = Spill::create(&path).unwrap();
    let mut text = String::from("# WHATIF v1 head\n");
    let mut audit = replay::Frame::new(registry, &[]);
    audit.set_spill(Some(&mut spill));
    let mut longest = 0;
    for _ in 0..rounds {
        audit.batch("native_command", &batch, |_| None, &mut text);
        longest = longest.max(text.len());
    }
    drop(audit);
    assert!(longest < SPILL_CHUNK + 4096, "{longest}");
    spill.drain(&mut text);
    assert!(spill.finish().is_ok());
    let spilled = std::fs::read_to_string(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert!(spilled == whole);
}
