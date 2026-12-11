//! fixm4gapc: two edges of fixm4gapb's first-contents producer question. A plane the log refuses is a named line of the
//! draw's report (never dropped), and a plane whose layout gives one span for every layer is asked once, not once per
//! layer (a repeated span could never read as one contiguous operand).
use super::fixm4gapb::{expected, fixture, range_of, recorder, view, write_of};
use super::*;
use crate::gpu::native_frame::images::writer_spans::resource;
use crate::gpu::native_frame::issue::allwhy::what_if::wifdraw::attach_t::{self, PlaneRefusal};
use crate::gpu::native_frame::issue::allwhy::writer_log::{Home, ReadVersion, Resource, Strength};
use crate::gpu::native_frame::issue::seam::Unrun;
use crate::gpu::native_frame::issue::allwhy::what_if::wifdraw::test_plane_lines;
use rdna::seal::Provenance;

const INITIAL: &str = "draw.target.initial_contents";

/// A depth target of `layers` layers over the one-layer fixture's registers, its held image made for the same layers.
fn layered(stencil: bool, layers: u32) -> (Rig, TargetSpec) {
    let regs = depth_regs(stencil, false);
    let t = TargetSpec { layers, slice_count: layers, ..depth_target_spec(&regs).unwrap() };
    let mut rig = Rig::new();
    rig.0.surf_insert(t.base, depth_entry(t, &regs));
    (rig, t)
}

fn layer_cells(planes: &[(&'static str, Vec<(std::ops::Range<u64>, ReadVersion)>)], plane: &str) -> Vec<std::ops::Range<u64>> {
    planes.iter().find(|(name, _)| *name == plane).map(|(_, cells)| cells.iter().map(|(r, _)| r.clone()).collect()).unwrap_or_default()
}

fn lines(scope: &Scope) -> Vec<(&'static str, &'static str, Outcome, u8, Option<u64>)> {
    test_plane_lines(scope, AT)
}

#[test]
fn fixm4gapc_layered_stencil_asks_one_question_per_layer_span() {
    // The stencil layout's own layer ranges (`layer_range`) cut the plane per layer; the layers are contiguous and the
    // operand is one when one command wrote them all.
    let (rig, t) = layered(true, 3);
    let planes = rig.0.target_contents_planes(&t);
    let stencil = layer_cells(&planes, "stencil");
    let depth = layer_cells(&planes, "depth");
    assert_eq!((stencil.len(), depth.len()), (3, 3), "one question per layer span, each plane");
    let layout = rig.0.active.surfaces.get(&t.base).unwrap().depth_layout.unwrap().stencil.unwrap();
    for (layer, cell) in stencil.iter().enumerate() {
        let r = layout.layer_range(layer as u32).unwrap();
        assert_eq!(*cell, r.base..r.base + r.len);
    }
    assert!(stencil.windows(2).all(|w| w[0].end == w[1].start), "the layer spans are contiguous");
    let all: Vec<_> = planes.iter().flat_map(|(_, cells)| cells.iter().map(|c| write_of(c, Strength::Definite))).collect();
    let rec = recorder(&[&all]);
    let writer = attach_t::planes_writer(&view(&rec), &planes, &mut Default::default()).expect("one command wrote every layer of both planes");
    let Provenance::OrderedImageWriter { bytes, .. } = &writer.provenance else { panic!("image writer") };
    assert!(bytes.start <= stencil[0].start && bytes.end >= stencil[2].end);
    // Layers written by different commands are no single operand: refused for what they are, not for a repeated span.
    let stencil_cells = &planes.iter().find(|(name, _)| *name == "stencil").unwrap().1;
    let split = recorder(&[&[write_of(&stencil_cells[0], Strength::Definite), write_of(&stencil_cells[1], Strength::Definite)],
        &[write_of(&stencil_cells[2], Strength::Definite)]]);
    assert_eq!(attach_t::planes_writer(&view(&split), &[("stencil", stencil_cells.clone())], &mut Default::default()).err(),
        Some(PlaneRefusal { plane: "stencil", reason: "writer_multiple_versions" }));
    // The same layers written by one command in the order that command published them are one producer, not three.
    let one = recorder(&[&[write_of(&stencil_cells[0], Strength::Definite), write_of(&stencil_cells[1], Strength::Definite),
        write_of(&stencil_cells[2], Strength::Definite)]]);
    let operand = attach_t::planes_writer(&view(&one), &[("stencil", stencil_cells.clone())], &mut Default::default()).unwrap();
    let Provenance::OrderedImageWriter { writer, bytes, .. } = &operand.provenance else { panic!("image writer") };
    assert_eq!(*bytes, stencil[0].start..stencil[2].end);
    let firsts: Vec<_> = stencil_cells.iter().map(|c| match attach_t::attachment_writer(&view(&one), std::slice::from_ref(c), &mut Default::default()).unwrap().provenance {
        Provenance::OrderedImageWriter { writer, .. } => writer.version, _ => unreachable!() }).collect();
    assert!(firsts.windows(2).all(|w| w[0] < w[1]) && writer.version == firsts[2], "the operand's version is the last layer write");
    // Must change nothing: one layer, one cell per plane, the fixm4gapb cells.
    let (one, t1, _) = fixture(true, false);
    let planes = one.0.target_contents_planes(&t1);
    assert_eq!(planes.iter().map(|(n, c)| (*n, c.len())).collect::<Vec<_>>(), vec![("depth", 1), ("stencil", 1)]);
    assert_eq!(planes[1].1[0], expected(&one, &t1, vk::ImageAspectFlags::STENCIL, 0));
}

#[test]
fn fixm4gapc_a_stencil_span_shared_by_every_layer_is_asked_once() {
    let (mut rig, t) = layered(true, 3);
    // The layout gives no per-layer range: the image's whole stencil plane stands for every layer, as `resident` publishes it.
    let e = rig.0.active.surfaces.get_mut(&t.base).unwrap();
    e.depth_layout = e.depth_layout.map(|d| DepthLayout { stencil: None, ..d });
    let whole = e.stencil.map(|(base, len)| base..base + len).unwrap();
    let image = e.image;
    let planes = rig.0.target_contents_planes(&t);
    assert_eq!(layer_cells(&planes, "stencil"), vec![whole.clone()], "one question for the shared span");
    assert_eq!(layer_cells(&planes, "depth").len(), 3, "the depth plane keeps one question per layer");
    let last = ReadVersion::Ordered(resource(image, vk::ImageAspectFlags::STENCIL, 0, 2, Home::Resident));
    assert_eq!(planes.iter().find(|(n, _)| *n == "stencil").unwrap().1[0].1, last, "asked under the last bound layer");
    // What the old per-layer repetition gave: the same span three times is no contiguous operand.
    let repeated: Vec<_> = (0..3).map(|l| (whole.clone(),
        ReadVersion::Ordered(resource(image, vk::ImageAspectFlags::STENCIL, 0, l, Home::Resident)))).collect();
    let write = |layer| (range_of(&whole), resource(image, vk::ImageAspectFlags::STENCIL, 0, layer, Home::Resident), Strength::Definite);
    // A command that wrote every layer (each under its own resource, the whole plane each time): known.
    let all = recorder(&[&[write(0), write(1), write(2)]]);
    assert!(attach_t::attachment_writer(&view(&all), &repeated, &mut Default::default()).is_err(), "the repetition is refused (ambiguous: the other layers wrote later)");
    let stencil_only = [planes.iter().find(|(n, _)| *n == "stencil").unwrap().clone()];
    assert!(attach_t::planes_writer(&view(&all), &stencil_only, &mut Default::default()).is_ok(), "asked once, the producer is known");
    // Another command wrote layer 0 after it: a later write the question cannot rule out, the named ambiguity.
    let later = recorder(&[&[write(0), write(1), write(2)], &[write(0)]]);
    assert_eq!(attach_t::planes_writer(&view(&later), &stencil_only, &mut Default::default()).err(),
        Some(PlaneRefusal { plane: "stencil", reason: "writer_ambiguous" }));
    // No write at all: named, as before.
    let none = recorder(&[&[(GuestRange { base: 0x7000_0000, len: 0x100 }, Resource::Buffer, Strength::Definite)]]);
    assert_eq!(attach_t::planes_writer(&view(&none), &stencil_only, &mut Default::default()).err(),
        Some(PlaneRefusal { plane: "stencil", reason: "writer_unrecorded" }));
    // Must change nothing: one bound layer is one cell, whatever the layout gives.
    let single = TargetSpec { slice: 1, slice_count: 1, ..t };
    assert_eq!(layer_cells(&rig.0.target_contents_planes(&single), "stencil"), vec![whole]);
}

#[test]
fn fixm4gapc_a_refused_plane_is_a_named_line() {
    // Every plane's refusal is its own named line: the plane in the rule's source, the refusal as reason and outcome.
    for (plane, text) in [("color", "colour plane"), ("depth", "depth plane"), ("stencil", "stencil plane")] {
        for reason in ["writer_ambiguous", "writer_unrecorded", "writer_multiple_versions"] {
            let mut scope = Scope::default();
            Visit { at: AT, scope: &mut scope }.report_plane_refusal(3, 0x1234, PlaneRefusal { plane, reason });
            let seen = lines(&scope);
            assert_eq!(seen.len(), 1, "{plane} {reason}");
            let (source, got, outcome, part, base) = seen[0];
            assert!(source.contains(text), "{source}");
            assert_eq!((got, outcome, part, base), (reason, Outcome::Unresolved(reason), 3, Some(0x1234)));
        }
    }
    // A pending metadata clear is a decided no-question, not a refusal.
    let mut scope = Scope::default();
    let clear = PlaneRefusal { plane: "-", reason: super::super::super::target_spec::CONTENTS_CLEAR_PENDING };
    Visit { at: AT, scope: &mut scope }.report_plane_refusal(0, 0x1234, clear);
    assert_eq!(lines(&scope).iter().map(|l| (l.1, l.2)).collect::<Vec<_>>(), vec![(clear.reason, Outcome::Exact(true))]);
}

#[test]
fn fixm4gapc_the_bind_reports_the_refused_plane_and_changes_nothing_else() {
    let present = OneRun { base: DEPTH, bytes: vec![0; 0x10000], save_holes: Vec::new() };
    let regs = depth_regs(true, false);
    let t = depth_target_spec(&regs).unwrap();
    let mut rig = Rig::new();
    let mut held = depth_entry(t, &regs);
    cached_view(&mut held, t);
    rig.0.surf_insert(DEPTH, held);
    rig.0.depth_bindings.stencil_of.insert(STENCIL, DEPTH);
    let depth = expected(&rig, &t, vk::ImageAspectFlags::DEPTH, 0);
    let both = recorder(&[&[write_of(&depth, Strength::Definite),
        write_of(&expected(&rig, &t, vk::ImageAspectFlags::STENCIL, 0), Strength::Definite)]]);
    let depth_only = recorder(&[&[write_of(&depth, Strength::Definite)]]);
    let mut bind = |rig: &mut Rig, view: Option<&crate::gpu::native_frame::issue::allwhy::WriterView>| {
        let mut scope = Scope::seal_fixture();
        scope.attachment_writers = view.cloned();
        let mut rec = NoteRecorder::default();
        let mut holes = HoleList::default();
        let mut io = Io { arena: &present, rec: &mut rec, holes: &mut holes };
        let mut visit = Visit { at: AT, scope: &mut scope };
        let result = rig.0.bind_depth_with::<true, false>(&mut io, &regs, false, Some(&mut visit)).map(|_| ());
        drop(visit);
        scope.attachment_writers = None;
        let seen = lines(&scope);
        (result, seen, scope.take_target_sealed().len())
    };
    // Both planes produced by the one command: no refusal, no line.
    let (result, seen, _) = bind(&mut rig, Some(&view(&both)));
    assert_eq!((result, seen.len()), (Ok(()), 0));
    // The stencil plane has no executed producer: its refusal is named, the bind's result is the same.
    let (result, seen, _) = bind(&mut rig, Some(&view(&depth_only)));
    assert_eq!(result, Ok(()));
    assert_eq!(seen.len(), 1);
    assert!(seen[0].0.contains("stencil plane") && seen[0].1 == "writer_unrecorded" && seen[0].2 == Outcome::Unresolved("writer_unrecorded"));
    assert_eq!((seen[0].3, seen[0].4), (8, Some(DEPTH)));
    // Must change nothing: no held view asks nothing and reports nothing; the result is the same.
    let (result, seen, _) = bind(&mut rig, None);
    assert_eq!((result, seen.len()), (Ok(()), 0));
    let _ = Unrun::default();
}
