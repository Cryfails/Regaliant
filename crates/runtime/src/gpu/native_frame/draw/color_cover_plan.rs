//! Unit fixtures for the DONT_CARE colour load (piece fixm6a1): the production colour pass opening (`Plan::open_proved`)
//! with a draw's overwrite proof, over a store holding the bound colour target in a legal ledger state.
//! Rows 30 to 35 of the piece's coverage: the area, a clear, `Overwrite::NONE`, the Vulkan encoding, the resolve path, unproven holes.
use super::*;
use super::color_cover::Overwrite;
use crate::gpu::native_frame::images::Fixm3b1AttachmentRig as Rig;
use crate::gpu::native_frame::issue::allwhy::what_if::Scope;
use crate::gpu::native_frame::issue::seam::{Io, Unrun, fakes::{HoleList, NoShaders, NoteRecorder, OneRun}};

const AT: At = At { queue: 0, submit: 0, seq: 3, packet: 0x40 };
const NEEDED: super::super::images::CoverRect = (0, 0, 8, 8);
const PREFERRED: super::super::images::CoverRect = (0, 0, 16, 8);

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

    /// `open_proved` of slot 0 (not observed): the plan.
    fn open(&mut self, clear: Option<[u32; 4]>, overwrite: Overwrite) -> color_pass::Plan {
        let read = self.read();
        let images = self.rig.images();
        let mut cx = Ctx::replay(Io { arena: &self.arena, rec: &mut self.rec, holes: &mut self.holes }, images, &NoShaders, &mut self.unrun);
        color_pass::Plan::open_proved::<false>(&mut cx, &mut BTreeSet::new(), &[Some(read)], &[clear], NEEDED, PREFERRED, overwrite, None, None, None).unwrap()
    }

    /// The same observed, with the WhatIf visit of the command: the slot's diagnostic row is reported.
    fn open_observed(&mut self, overwrite: Overwrite) -> ColorLoad {
        let read = self.read();
        let mut scope = Scope::seal_fixture();
        let mut visit = DrawVisit { at: AT, scope: &mut scope };
        let images = self.rig.images();
        let mut cx = Ctx::replay(Io { arena: &self.arena, rec: &mut self.rec, holes: &mut self.holes }, images, &NoShaders, &mut self.unrun);
        let plan = color_pass::Plan::open_proved::<true>(&mut cx, &mut BTreeSet::new(), &[Some(read)], &[None], NEEDED, PREFERRED, overwrite,
            Some(&mut allwhy::Evidence::default()), Some(&mut visit), None).unwrap();
        plan.colors[0].unwrap().1
    }
}

fn overwrite(cover: super::super::images::CoverRect) -> Overwrite {
    Overwrite { slots: 1, cover }
}

#[test]
fn color_cover_plan_area_row_30() {
    // The cover holds the preferred area: the area choice is today's (the loaded-slot rule picks the preferred area).
    let plan = Case::new(true).open(None, overwrite(PREFERRED));
    assert_eq!(plan.colors[0].unwrap().1, ColorLoad::DontCare);
    assert_eq!(plan.area, PREFERRED);
    // The cover holds only the needed area and the old contents are unproven: the slot is proved for that area, so the
    // instance opens with it.
    let plan = Case::new(false).open(None, overwrite(NEEDED));
    assert_eq!(plan.colors[0].unwrap().1, ColorLoad::DontCare);
    assert_eq!(plan.area, NEEDED);
    // The cover holds only the needed area but the old contents are proved over the whole preferred area: the load stays, the
    // preferred area stays (one pass is shared between scissors, as before).
    let plan = Case::new(true).open(None, overwrite(NEEDED));
    assert_eq!((plan.colors[0].unwrap().1, plan.area), (ColorLoad::Load, PREFERRED));
    // The cover misses a column of the needed area: the slot keeps today's decision (a LOAD when proved, the diagnostic when not).
    for cover in [(0, 0, 7, 8), (0, 1, 8, 8)] {
        let plan = Case::new(true).open(None, overwrite(cover));
        assert_eq!(plan.colors[0].unwrap().1, ColorLoad::Load);
        let plan = Case::new(false).open(None, overwrite(cover));
        assert_eq!(plan.colors[0].unwrap().1, ColorLoad::Diagnostic);
    }
}

#[test]
fn color_cover_plan_clear_row_31() {
    // A game clear always wins over a passing proof.
    let plan = Case::new(true).open(Some([1, 2, 3, 4]), overwrite(PREFERRED));
    assert_eq!(plan.colors[0].unwrap().1, ColorLoad::Clear([1, 2, 3, 4]));
}

#[test]
fn color_cover_plan_none_changes_nothing_row_32() {
    // Overwrite::NONE (and a proof that names another slot) is today's plan: Load, Clear and the run-all diagnostic.
    for overwrite in [Overwrite::NONE, Overwrite { slots: 2, cover: PREFERRED }] {
        let plan = Case::new(true).open(None, overwrite);
        assert_eq!((plan.colors[0].unwrap().1, plan.area), (ColorLoad::Load, PREFERRED));
        let plan = Case::new(true).open(Some([0; 4]), overwrite);
        assert_eq!(plan.colors[0].unwrap().1, ColorLoad::Clear([0; 4]));
        let mut case = Case::new(false);
        let plan = case.open(None, overwrite);
        assert_eq!(plan.colors[0].unwrap().1, ColorLoad::Diagnostic);
        assert!(!case.holes.0.is_empty());
    }
}

#[test]
fn color_cover_plan_encoding_row_33() {
    let view = ash::vk::ImageView::null();
    let layout = ash::vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
    let info = ColorLoad::DontCare.attachment(view, layout, None);
    assert_eq!(info.load_op, ash::vk::AttachmentLoadOp::DONT_CARE);
    assert_eq!(info.store_op, ash::vk::AttachmentStoreOp::STORE);
}

#[test]
fn color_cover_plan_resolve_row_34() {
    // The fixed resolve's source load passes no proof: the same load as before.
    let mut case = Case::new(true);
    let read = case.read();
    let images = case.rig.images();
    let mut cx = Ctx::replay(Io { arena: &case.arena, rec: &mut case.rec, holes: &mut case.holes }, images, &NoShaders, &mut case.unrun);
    let plan = resolve_source_load::<false>(&mut cx, &mut BTreeSet::new(), DistinctResolveSource(read), None, NEEDED, None, None).unwrap();
    assert_eq!(plan.colors[0].unwrap().1, ColorLoad::Load);
}

#[test]
fn color_cover_plan_unproven_holes_row_35() {
    // The old bytes are unproven (a hole the load would name), but the draw overwrites them: DONT_CARE, no hole named, no taint.
    let mut case = Case::new(false);
    let plan = case.open(None, overwrite(PREFERRED));
    assert_eq!(plan.colors[0].unwrap().1, ColorLoad::DontCare);
    assert!(case.holes.0.is_empty());
    // Observed: the same load, the diagnostic row reports "not diagnostic".
    assert_eq!(Case::new(false).open_observed(overwrite(PREFERRED)), ColorLoad::DontCare);
}
