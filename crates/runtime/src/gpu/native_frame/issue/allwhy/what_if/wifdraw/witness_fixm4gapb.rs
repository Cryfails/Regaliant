//! fixm4gapb: the first-contents producer question of a depth or stencil target, asked once per bound plane. The
//! executed-write log publishes a depth-and-stencil image's two planes as two aspects (`writer_spans::resident`), so a
//! question on the image's union aspect names a subresource no write is ever published under.
use super::*;
use crate::gpu::native_frame::images::fixm2a2_writers::writer_recorder_for;
use crate::gpu::native_frame::images::writer_spans::resource;
use crate::gpu::native_frame::issue::allwhy::WriterView;
use crate::gpu::native_frame::issue::allwhy::what_if::wifdraw::attach_t::{self, PlaneRefusal};
use crate::gpu::native_frame::issue::allwhy::writer_log::{Extent, Home, Predication, ReadVersion, Resource, Strength, WriterFence, WriterOwner};
use crate::gpu::native_frame::issue::allwhy::{CollectWithWhatIf, ReplayDiagnostics};
use crate::gpu::native_frame::issue::seam::{Unrun, fakes::WriterRecorder};
use rdna::seal::Provenance;

type Cells = Vec<(std::ops::Range<u64>, ReadVersion)>;

pub(super) fn range_of(r: &std::ops::Range<u64>) -> GuestRange {
    GuestRange { base: r.start, len: r.end - r.start }
}

/// A recorder holding the given commands, in order, each publishing its writes. A command's `seq` is its position.
pub(super) fn recorder(commands: &[&[(GuestRange, Resource, Strength)]]) -> WriterRecorder {
    let mut frame = CollectWithWhatIf::start(&Default::default(), 0);
    let mut recorder = WriterRecorder::default();
    let unrun = Unrun::default();
    recorder.0.attach(CollectWithWhatIf::collecting(&mut frame));
    for (i, writes) in commands.iter().enumerate() {
        let owner = WriterOwner { at: AT_AT { queue: 2, seq: 1 + i as u64, submit: 1, packet: 0 }, opcode: 0x37 };
        recorder.0.command(Some(owner), Predication::Unconditional, &unrun);
        for &(range, resource, strength) in *writes {
            recorder.0.recorded(Some(&unrun)).unwrap().push(Extent::exact(range).unwrap(), strength, resource, None);
        }
    }
    recorder.0.finish(true);
    recorder
}
use crate::gpu::native_frame::compute::At as AT_AT;

pub(super) fn view(recorder: &WriterRecorder) -> WriterView {
    recorder.0.read_view(&Unrun::default()).expect("active WhatIf index")
}

pub(super) fn fixture(stencil: bool, htile: bool) -> (Rig, TargetSpec, Regs) {
    let regs = depth_regs(stencil, htile);
    let t = depth_target_spec(&regs).unwrap();
    let mut rig = Rig::new();
    rig.0.surf_insert(t.base, depth_entry(t, &regs));
    (rig, t, regs)
}

/// The cells the production rule must give: the depth plane by the LOAD cell rule, the stencil plane by its layer range.
pub(super) fn expected(rig: &Rig, t: &TargetSpec, aspect: vk::ImageAspectFlags, layer: u32) -> (std::ops::Range<u64>, ReadVersion) {
    let e = rig.0.active.surfaces.get(&t.base).unwrap();
    let (start, stop) = if aspect == vk::ImageAspectFlags::STENCIL {
        let r = e.depth_layout.unwrap().stencil.unwrap().layer_range(layer).unwrap();
        (r.base, r.base + r.len)
    } else {
        e.cell_span(0, layer).unwrap()
    };
    (start..stop, ReadVersion::Ordered(resource(e.image, aspect, 0, layer, Home::Resident)))
}

pub(super) fn write_of(cell: &(std::ops::Range<u64>, ReadVersion), strength: Strength) -> (GuestRange, Resource, Strength) {
    let ReadVersion::Ordered(res) = cell.1 else { panic!("ordered cell") };
    (range_of(&cell.0), res, strength)
}

fn producer(w: &attach_t::AttachmentWriter) -> (rdna::seal::Occurrence, std::ops::Range<u64>, u64) {
    let Provenance::OrderedImageWriter { writer, bytes, read_position } = &w.provenance else { panic!("image writer") };
    (*writer, bytes.clone(), *read_position)
}

const DEPTH_ONLY: &str = "depth";
const STENCIL_ONLY: &str = "stencil";

#[test]
fn fixm4gapb_depth_only_target_asks_the_depth_plane() {
    let (rig, t, _) = fixture(false, false);
    let want = expected(&rig, &t, vk::ImageAspectFlags::DEPTH, 0);
    let planes = rig.0.target_contents_planes(&t);
    assert_eq!(planes.len(), 1);
    assert_eq!((planes[0].0, &planes[0].1[..]), (DEPTH_ONLY, std::slice::from_ref(&want)));
    // The held image's own aspect is the depth plane's: the write published under it answers the one question.
    let rec = recorder(&[&[write_of(&want, Strength::Definite)]]);
    let view = view(&rec);
    let writer = attach_t::planes_writer(&view, &planes, &mut Default::default()).expect("one known producer");
    assert_eq!(producer(&writer).1, want.0);
    assert_eq!(writer.provenance, attach_t::attachment_writer(&view, &planes[0].1, &mut Default::default()).unwrap().provenance);
    // No write of the depth plane: the named refusal is the depth plane's.
    let none = recorder(&[&[(GuestRange { base: 0x7000_0000, len: 0x100 }, Resource::Buffer, Strength::Definite)]]);
    assert_eq!(attach_t::planes_writer(&view_of(&none), &planes, &mut Default::default()).err(), Some(PlaneRefusal { plane: DEPTH_ONLY, reason: "writer_unrecorded" }));
}

fn view_of(rec: &WriterRecorder) -> WriterView {
    view(rec)
}

#[test]
fn fixm4gapb_stencil_only_target_asks_the_stencil_plane() {
    let (mut rig, t, _) = fixture(true, false);
    // A stencil-only format binds the stencil plane alone; the held image has only that aspect.
    rig.0.active.surfaces.get_mut(&t.base).unwrap().aspect = vk::ImageAspectFlags::STENCIL;
    let only = TargetSpec { format: vk::Format::S8_UINT, ..t };
    let want = expected(&rig, &t, vk::ImageAspectFlags::STENCIL, 0);
    let planes = rig.0.target_contents_planes(&only);
    assert_eq!(planes.len(), 1);
    assert_eq!((planes[0].0, &planes[0].1[..]), (STENCIL_ONLY, std::slice::from_ref(&want)));
    let rec = recorder(&[&[write_of(&want, Strength::Definite)]]);
    let writer = attach_t::planes_writer(&view(&rec), &planes, &mut Default::default()).expect("one known producer");
    assert_eq!(producer(&writer).1, want.0);
    // A write under the depth aspect over the same bytes is no write of the stencil plane: it is a candidate the log
    // cannot rule out, the named ambiguity (never the stencil plane's producer).
    let e = rig.0.active.surfaces.get(&t.base).unwrap();
    let wrong = recorder(&[&[(range_of(&want.0), resource(e.image, vk::ImageAspectFlags::DEPTH, 0, 0, Home::Resident), Strength::Definite)]]);
    assert_eq!(attach_t::planes_writer(&view(&wrong), &planes, &mut Default::default()).err(), Some(PlaneRefusal { plane: STENCIL_ONLY, reason: "writer_ambiguous" }));
}

#[test]
fn fixm4gapb_depth_and_stencil_target_asks_each_plane() {
    let (rig, t, _) = fixture(true, false);
    let depth = expected(&rig, &t, vk::ImageAspectFlags::DEPTH, 0);
    let stencil = expected(&rig, &t, vk::ImageAspectFlags::STENCIL, 0);
    assert!(depth.0.end <= stencil.0.start || stencil.0.end <= depth.0.start, "the planes are disjoint memory");
    let planes = rig.0.target_contents_planes(&t);
    assert_eq!(planes.iter().map(|(name, cells)| (*name, cells.clone())).collect::<Vec<_>>(),
        vec![(DEPTH_ONLY, vec![depth.clone()]), (STENCIL_ONLY, vec![stencil.clone()])]);

    // One command wrote both planes: one operand, covering both planes' bytes.
    let both = recorder(&[&[write_of(&depth, Strength::Definite), write_of(&stencil, Strength::Definite)]]);
    let writer = attach_t::planes_writer(&view(&both), &planes, &mut Default::default()).expect("one known producer for both planes");
    let (occurrence, bytes, _) = producer(&writer);
    assert_eq!(bytes, depth.0.start.min(stencil.0.start)..depth.0.end.max(stencil.0.end));
    let each: Vec<_> = planes.iter().map(|(_, cells)| producer(&attach_t::attachment_writer(&view(&both), cells, &mut Default::default()).unwrap())).collect();
    assert!(each.iter().all(|(w, ..)| (w.command, w.generation) == (occurrence.command, occurrence.generation)),
        "each plane's own question has the operand's producing command");
    assert_eq!(each.iter().map(|(w, ..)| w.version).max(), Some(occurrence.version), "the operand's version is the last plane write");
    assert_ne!(each[0].0.version, each[1].0.version, "one command's two planes are two log positions");

    // Only one plane written: the other plane's own question is refused and named.
    let depth_only = recorder(&[&[write_of(&depth, Strength::Definite)]]);
    assert_eq!(attach_t::planes_writer(&view(&depth_only), &planes, &mut Default::default()).err(), Some(PlaneRefusal { plane: STENCIL_ONLY, reason: "writer_unrecorded" }));
    let stencil_only = recorder(&[&[write_of(&stencil, Strength::Definite)]]);
    assert_eq!(attach_t::planes_writer(&view(&stencil_only), &planes, &mut Default::default()).err(), Some(PlaneRefusal { plane: DEPTH_ONLY, reason: "writer_unrecorded" }));

    // A later MAY write over the stencil plane alone is that plane's ambiguity.
    let may = recorder(&[
        &[write_of(&depth, Strength::Definite), write_of(&stencil, Strength::Definite)],
        &[write_of(&stencil, Strength::May)],
    ]);
    assert_eq!(attach_t::planes_writer(&view(&may), &planes, &mut Default::default()).err(), Some(PlaneRefusal { plane: STENCIL_ONLY, reason: "writer_ambiguous" }));

    // Two different commands wrote the planes: no single operand, refused under the later plane's name.
    let two = recorder(&[&[write_of(&depth, Strength::Definite)], &[write_of(&stencil, Strength::Definite)]]);
    assert_eq!(attach_t::planes_writer(&view(&two), &planes, &mut Default::default()).err(), Some(PlaneRefusal { plane: STENCIL_ONLY, reason: "writer_multiple_versions" }));

    // The union aspect the old question named is no subresource a write is published under: the plane writes over those
    // bytes are only candidates to it, never its known producer.
    let e = rig.0.active.surfaces.get(&t.base).unwrap();
    assert_eq!(e.aspect, vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL);
    let union = ReadVersion::Ordered(resource(e.image, e.aspect, 0, 0, Home::Resident));
    let old = vec![(depth.0.clone(), union)];
    assert_eq!(attach_t::attachment_writer(&view(&both), &old, &mut Default::default()).err(), Some("writer_ambiguous"));
}

#[test]
fn fixm4gapb_stencil_target_over_a_depth_only_image_has_no_stencil_cell() {
    // The target binds a stencil plane the held image has no aspect for: no cell, named, whatever the depth plane has.
    let (mut rig, t, _) = fixture(true, false);
    rig.0.active.surfaces.get_mut(&t.base).unwrap().aspect = vk::ImageAspectFlags::DEPTH;
    let depth = expected(&rig, &t, vk::ImageAspectFlags::DEPTH, 0);
    let planes = rig.0.target_contents_planes(&t);
    assert_eq!(planes.iter().map(|(name, cells)| (*name, cells.len())).collect::<Vec<_>>(), vec![(DEPTH_ONLY, 1), (STENCIL_ONLY, 0)]);
    let rec = recorder(&[&[write_of(&depth, Strength::Definite)]]);
    assert_eq!(attach_t::planes_writer(&view(&rec), &planes, &mut Default::default()).err(), Some(PlaneRefusal { plane: STENCIL_ONLY, reason: "writer_unrecorded" }));
}

#[test]
fn fixm4gapb_colour_target_asks_what_it_asked_before() {
    let regs = color_regs();
    let t = color_target_spec(&regs, 0).unwrap();
    let mut rig = Rig::new();
    rig.0.surf_insert(COLOR, color_entry(t));
    let e = rig.0.active.surfaces.get(&COLOR).unwrap();
    let (start, stop) = e.cell_span(0, 0).unwrap();
    let before = vec![(start..stop, ReadVersion::Ordered(resource(e.image, e.aspect, 0, 0, Home::Resident)))];
    let planes = rig.0.target_contents_planes(&t);
    assert_eq!(planes, vec![("color", before.clone())]);
    assert_eq!(rig.0.target_contents_cells(&t), before);
    let rec = recorder(&[&[write_of(&before[0], Strength::Definite)]]);
    let view = view(&rec);
    let one = attach_t::planes_writer(&view, &planes, &mut Default::default()).unwrap();
    let old = attach_t::attachment_writer(&view, &before, &mut Default::default()).unwrap();
    assert_eq!((one.provenance, one.generation), (old.provenance, old.generation));
    // The same writer recorder the colour test of fixm4gap uses gives the same answer.
    let theirs = writer_recorder_for(range_of(&before[0].0), match before[0].1 { ReadVersion::Ordered(r) => r, _ => unreachable!() }, Some(Strength::May));
    assert_eq!(attach_t::planes_writer(&view_of(&theirs), &planes, &mut Default::default()).err(), Some(PlaneRefusal { plane: "color", reason: "writer_ambiguous" }));
    // No image held at the base: no plane, the old refusal.
    let empty = Rig::new();
    assert!(empty.0.target_contents_planes(&t).is_empty() && empty.0.target_contents_cells(&t).is_empty());
    assert_eq!(attach_t::planes_writer(&view, &[], &mut Default::default()).err(), Some(PlaneRefusal { plane: "-", reason: "writer_unrecorded" }));
}

#[test]
fn fixm4gapb_pending_htile_clear_asks_no_writer() {
    let (mut rig, t, regs) = fixture(true, true);
    let meta = htile_bind(&regs, &t);
    let (lo, hi) = meta.void_range();
    let depth = expected(&rig, &t, vk::ImageAspectFlags::DEPTH, 0);
    let stencil = expected(&rig, &t, vk::ImageAspectFlags::STENCIL, 0);
    let rec = recorder(&[&[write_of(&depth, Strength::Definite), write_of(&stencil, Strength::Definite)]]);
    let view = view(&rec);
    assert!(rig.0.target_contents_writer(&t, Some(&meta), &view, &mut Default::default()).is_ok(), "no clear pending: both planes asked");
    rig.0.refills.meta.add(lo, hi, 0);
    assert_eq!(rig.0.target_contents_writer(&t, Some(&meta), &view, &mut Default::default()).err(),
        Some(PlaneRefusal { plane: "-", reason: super::super::super::target_spec::CONTENTS_CLEAR_PENDING }));
    rig.0.refills.meta.take(lo, hi);
}
