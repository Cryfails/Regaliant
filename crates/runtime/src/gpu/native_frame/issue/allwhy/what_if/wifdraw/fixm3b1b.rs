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
    let writer = attach_t::attachment_writer(&view, &rig.imgs.attachment_cells(&src, (0, 1))).expect("one known producer");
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
            rig.imgs.refuse_color_area(src.base, (0, 1), area);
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
        provenance: Provenance::OrderedWriters { frame: prefix.frame(), read_position: prefix.read_position(), operands },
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
