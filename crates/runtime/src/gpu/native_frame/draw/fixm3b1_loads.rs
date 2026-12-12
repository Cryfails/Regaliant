//! Unit fixtures for the attachment LOAD rows whose T input is read from the one executed-write log (piece
//! fixm3b1). Each case drives the production colour pass opening (`Plan::open`) or the fixed resolve's source
//! load (`resolve_source_load`) with the draw command's held executed-write view in its scope, a store holding
//! the bound colour target and legal ledger states, and records the exact input each decision was made on.
use super::*;
use crate::gpu::native_frame::images::Fixm3b1AttachmentRig as Rig;
use crate::gpu::native_frame::issue::allwhy::what_if::Scope;
use crate::gpu::native_frame::issue::allwhy::{WriterView, writer_log::Strength};
use crate::gpu::native_frame::issue::seam::{Io, Unrun, fakes::{HoleList, NoShaders, NoteRecorder, OneRun}};
use rdna::seal::{Input, WitnessBatch};

const AT: At = At { queue: 0, submit: 0, seq: 3, packet: 0x40 };
const AREA: super::super::images::CoverRect = (0, 0, 16, 8);

struct Case {
    rig: Rig,
    arena: OneRun,
    rec: NoteRecorder,
    holes: HoleList,
    unrun: Unrun,
}

impl Case {
    fn new(proved: bool) -> Self {
        Self {
            rig: Rig::new(proved),
            arena: OneRun { base: 0x10_0000, bytes: vec![0; 0x1000], save_holes: Vec::new() },
            rec: NoteRecorder(Vec::new()),
            holes: HoleList::default(),
            unrun: Unrun { run_all: true, ..Unrun::default() },
        }
    }

    fn read(&self) -> color_pass::Read {
        color_pass::Read { surface: self.rig.surface, level: 0, layers: (0, 1), samples: 1 }
    }

    /// One colour pass opening with `view` held for the command; the adopted load of slot 0.
    fn open(&mut self, clear: Option<[u32; 4]>, view: Option<&WriterView>, scope: &mut Scope) -> ColorLoad {
        let read = self.read();
        scope.attachment_writers = view.cloned();
        let mut visit = DrawVisit { at: AT, scope };
        let images = self.rig.images();
        let mut cx = Ctx::replay(Io { arena: &self.arena, rec: &mut self.rec, holes: &mut self.holes }, images, &NoShaders, &mut self.unrun);
        let plan = color_pass::Plan::open::<true>(&mut cx, &mut BTreeSet::new(), &[Some(read)], &[clear], AREA, AREA,
            Some(&mut allwhy::Evidence::default()), Some(&mut visit)).unwrap();
        visit.scope.attachment_writers = None;
        plan.colors[0].unwrap().1
    }

    /// The fixed resolve's source load with `view` held for the command.
    fn resolve(&mut self, clear: Option<[u32; 4]>, view: Option<&WriterView>, scope: &mut Scope) -> ColorLoad {
        let read = self.read();
        scope.attachment_writers = view.cloned();
        let mut visit = DrawVisit { at: AT, scope };
        let images = self.rig.images();
        let mut cx = Ctx::replay(Io { arena: &self.arena, rec: &mut self.rec, holes: &mut self.holes }, images, &NoShaders, &mut self.unrun);
        let plan = resolve_source_load::<true>(&mut cx, &mut BTreeSet::new(), DistinctResolveSource(read), clear, AREA,
            Some(&mut allwhy::Evidence::default()), Some(&mut visit)).unwrap();
        visit.scope.attachment_writers = None;
        plan.colors[0].unwrap().1
    }
}

fn events(scope: &Scope, check: &str) -> Vec<(&'static str, rdna::seal::InputKind)> {
    scope.sealed.events().filter(|(_, _, input)| input.row.check == check)
        .map(|(witness, _, input)| (witness.branch(), input.provenance.kind())).collect()
}

/// Both LOAD rows, proved and diagnostic, each on the one known producer of the cell; a CLEAR reads nothing;
/// an ambiguous producer and an absent view change nothing in the native load.
pub(crate) fn attachment_load_writers() -> (Vec<WitnessBatch>, Vec<Input>) {
    use rdna::seal::InputKind::{Exact, Premise, Tainted};
    let mut batches = Vec::new();
    let mut expected = Vec::new();
    for (check, row, specialization) in [
        ("draw.color_pass.diagnostic_load", color_pass::DIAGNOSTIC_LOAD_ROW, "color_pass_load"),
        ("draw.resolve.source_load_plan", RESOLVE_LOAD_ROW, "fixed_color_resolve"),
    ] {
        let resolve = check == "draw.resolve.source_load_plan";
        let (proved_branch, diagnostic_branch, clear_branch) = if resolve {
            ("draw.resolve.source_load_plan.load", "draw.resolve.source_load_plan.diagnostic_clear", "draw.resolve.source_load_plan.game_clear")
        } else {
            ("draw.color_pass.diagnostic_load.proved", "draw.color_pass.diagnostic_load.diagnostic", "draw.color_pass.diagnostic_load.clear")
        };
        let mut scope = Scope::seal_fixture();
        // One producer and one read position for both ledger states: the audit matches each branch on this input.
        let held = Case::new(true);
        let (recorder, view) = held.rig.writer_view(None);
        let (_later, ambiguous) = held.rig.writer_view(Some(Strength::May));
        expected.push(held.rig.expected(&view, row, AT, specialization));
        for proved in [true, false] {
            let mut case = Case::new(proved);
            let want = if proved { ColorLoad::Load } else { ColorLoad::Diagnostic };
            let branch = if proved { proved_branch } else { diagnostic_branch };
            let mut run = |case: &mut Case, clear, view: Option<&WriterView>, scope: &mut Scope| {
                if resolve { case.resolve(clear, view, scope) } else { case.open(clear, view, scope) }
            };
            assert_eq!(run(&mut case, None, Some(&view), &mut scope), want);
            assert_eq!(events(&scope, check).last(), Some(&(branch, Tainted)));
            // Must change nothing: without the view the same load, decided on the exact or premise input.
            assert_eq!(run(&mut case, None, None, &mut scope), want);
            let kind = if resolve && !proved { Premise } else { Exact };
            assert_eq!(events(&scope, check).last(), Some(&(branch, kind)));
            // A CLEAR reads no previous contents: no producer is asked.
            assert_eq!(run(&mut case, Some([0; 4]), Some(&view), &mut scope), ColorLoad::Clear([0; 4]));
            assert_eq!(events(&scope, check).last().map(|event| event.0), Some(clear_branch));
            assert_ne!(events(&scope, check).last().map(|event| event.1), Some(Tainted));
            // A later MAY write over the cell: the named refusal, and the native load decided on its own books.
            let before = events(&scope, check).iter().filter(|event| event.1 == Tainted).count();
            assert_eq!(run(&mut case, None, Some(&ambiguous), &mut scope), want);
            assert_eq!(events(&scope, check).iter().filter(|event| event.1 == Tainted).count(), before);
        }
        drop(recorder);
        batches.push(scope.take_sealed());
    }
    (batches, expected)
}

#[test]
fn fixm3b1_attachment_load_writers() {
    let (batches, expected) = attachment_load_writers();
    assert_eq!(batches.len(), 2);
    assert_eq!(expected.len(), 2);
    for (batch, input) in batches.iter().zip(&expected) {
        assert_eq!(batch.events().filter(|(_, _, seen)| *seen == input).count(), 2, "{input:?}");
    }
}
