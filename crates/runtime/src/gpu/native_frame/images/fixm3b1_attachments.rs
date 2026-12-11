//! Unit fixtures for the attachment rows whose T input is read from the one executed-write log (piece fixm3b1).
//! Each case drives the production carry visit (`visit_carried_cover`, the same per-cell call the frame start
//! makes) with the previous frame's executed-write view attached and legal frame-start books, and records the
//! exact input the decision was made on, so the shared audit can match it.
use super::*;
use super::issue::allwhy::WriterView;
use super::issue::allwhy::what_if::{Scope, wifdraw::attach_t};
use super::issue::allwhy::writer_log::{Attribution, ReadVersion, Strength};
use super::issue::seam::{Unrun, fakes::WriterRecorder};
use rdna::seal::{Input, Occurrence, Provenance, Run, WitnessBatch};

const COLOR: u64 = 0x10_0000;
const KEY: (u64, u32, u32) = (COLOR, 0, 0);
/// `writer_recorder_for` publishes its definite write as queue 2, sequence 1.
const WRITER: At = At { queue: 2, submit: 1, seq: 1, packet: 0 };

struct Rig(NativeImages);

impl Drop for Rig {
    fn drop(&mut self) {
        // Fixture entries have no owned Vulkan handles.
        self.0.active.surfaces.clear();
        self.0.contents.parked.clear();
        self.0.retirement.graveyard.clear();
        self.0.retirement.doomed.clear();
    }
}

fn color_entry() -> Entry {
    let desc = SurfaceDesc { sw_mode: 0, format: 56, width: 16, height: 8, levels: 1, slices: 1, linear_pitch: Some(64) };
    let layout = NativeLayout::new_evidence(&desc, detile::Pipes::NonRbPlus { pipes_log2: 4 }).expect("linear layout");
    super::tests::refill::entry(COLOR, layout, vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 1)
}

/// The frame that ended: an executed definite write of the cell's resident bytes (a later write of `later`
/// strength over it when asked), completed, viewed at its last position.
fn previous_frame(e: &Entry, later: Option<Strength>) -> (WriterRecorder, WriterView) {
    let (bytes, read) = attachment::carried_cover_read(e, KEY).expect("cell bytes");
    let ReadVersion::Ordered(resource) = read else { unreachable!("carry reads the ordered resident cell") };
    let range = GuestRange { base: bytes.start, len: bytes.end - bytes.start };
    let recorder = super::fixm2a2_writers::writer_recorder_for(range, resource, later);
    let view = recorder.0.read_view(&Unrun::default()).expect("active WhatIf index");
    (recorder, view)
}

/// The T input the audit requires, built from the fixture's own writer.
fn expected_input(view: &WriterView, e: &Entry) -> Input {
    let (bytes, read) = attachment::carried_cover_read(e, KEY).unwrap();
    let prefix = view.prefix().expect("fixture prefix");
    let mut version = None;
    view.visit_attribution(bytes.clone(), read, |piece| {
        let Attribution::Known(owner, at) = piece.result else { panic!("one definite writer of the cell") };
        assert_eq!(owner.at, WRITER);
        version = Some(at);
    }).unwrap();
    let version = version.unwrap();
    Input {
        row: attach_t::CARRIED_COVER, scenario: attach_t::CARRIED_SCENARIO, class: attach_t::CARRIED_CLASS,
        occurrence: Occurrence { command: Unrun::NO_CMD, version: prefix.read_position(), generation: version.frame },
        run: Run::Fixture,
        provenance: Provenance::OrderedImageWriter {
            writer: Occurrence { command: WRITER.cmd(), version: version.position, generation: version.frame },
            bytes,
            read_position: prefix.read_position(),
        },
        device_offer: 0,
        specialization: "carried_cover",
    }
}

fn frame() -> FrameStart {
    FrameStart { frame: 1, changed: Arc::default(), prev: PrevWrites::default(), memory: Arc::default() }
}

/// One carry decision through the production visit; returns its verdict, attribution refusal and witness count.
fn carry(rig: &Rig, frame: &FrameStart, view: Option<&WriterView>, scope: &mut Scope)
    -> (Result<(), &'static str>, Option<&'static str>, usize)
{
    let before = scope.draw_carry.len();
    let events = scope.sealed.events().count();
    rig.0.visit_carried_cover(frame, view, scope);
    assert_eq!(scope.draw_carry.len(), before + 1);
    let check = &scope.draw_carry[before];
    (check.verdict, check.writer, scope.sealed.events().count() - events)
}

pub(crate) fn carried_cover_writers() -> (WitnessBatch, Vec<Input>) {
    let mut rig = Rig(NativeImages::new());
    rig.0.surf_insert(COLOR, color_entry());
    rig.0.contents.ledger.cover.insert(KEY, Cover::Full);
    let (recorder, view) = previous_frame(&rig.0.active.surfaces.get(&COLOR).unwrap(), None);
    let expected = expected_input(&view, &rig.0.active.surfaces.get(&COLOR).unwrap());
    let mut scope = Scope::seal_fixture();

    // Every branch of the carry predicate on the same retained cell and the same known producer.
    let mut cases: Vec<(FrameStart, Result<(), &'static str>)> = Vec::new();
    cases.push((frame(), Ok(())));
    let mut f = frame();
    Arc::make_mut(&mut f.prev.ranges).add(COLOR - 1, COLOR);
    cases.push((f.clone(), Ok(())));
    Arc::make_mut(&mut f.prev.ranges).add(COLOR, COLOR + 1);
    cases.push((f, Err("carried_cover_previous_range_writer")));
    let mut f = frame();
    f.changed = Arc::new(BTreeSet::from([COLOR]));
    cases.push((f, Err("carried_cover_backing_block_changed")));
    let mut f = frame();
    f.prev.unknown_writer = true;
    cases.push((f, Err("carried_cover_previous_writer_extent_unknown")));
    let mut f = frame();
    f.prev.surfaces = Arc::new(BTreeSet::from([COLOR]));
    cases.push((f, Err("carried_cover_previous_surface_writer")));
    for (f, want) in &cases {
        assert_eq!(carry(&rig, f, Some(&view), &mut scope), (*want, None, 1));
        // Must change nothing: without a view the same native verdict, and no witness.
        assert_eq!(carry(&rig, f, None, &mut scope), (*want, None, 0));
    }
    // A volume colour image has no carried cell (the predicate's first arm), whatever its producer.
    rig.0.active.surfaces.get_mut(&COLOR).unwrap().volume = true;
    assert_eq!(carry(&rig, &frame(), Some(&view), &mut scope), (Err("carried_cover_cell_outside_color_image"), None, 1));
    rig.0.active.surfaces.get_mut(&COLOR).unwrap().volume = false;

    // A later MAY write over the cell: the producer is ambiguous, the native decision still runs unsealed.
    let (_later, ambiguous) = previous_frame(&rig.0.active.surfaces.get(&COLOR).unwrap(), Some(Strength::May));
    assert_eq!(carry(&rig, &frame(), Some(&ambiguous), &mut scope), (Ok(()), Some("writer_ambiguous"), 0));
    // No guest span for the cell (fixm3b1b, lead decision 12-11): nothing to attribute. The decision is sealed on
    // the absent span and the native missing-span arm is the stop that leaves it absent.
    rig.0.active.surfaces.get_mut(&COLOR).unwrap().range = None;
    assert!(attachment::carried_cover_read(rig.0.active.surfaces.get(&COLOR).unwrap(), KEY).is_none());
    let mut disjoint = frame();
    Arc::make_mut(&mut disjoint.prev.ranges).add(COLOR - 1, COLOR);
    assert_eq!(carry(&rig, &disjoint, Some(&view), &mut scope),
        (Err("carried_cover_cell_backing_span_missing"), None, 1));
    // Must change nothing: without a view the same native stop, and no witness.
    assert_eq!(carry(&rig, &disjoint, None, &mut scope), (Err("carried_cover_cell_backing_span_missing"), None, 0));
    drop(recorder);
    (scope.take_sealed(), vec![expected, absent_span_input()])
}

/// The missing-input obligation of the fixture's unspanned cell.
pub(crate) fn absent_span_input() -> Input {
    attach_t::carried_cover_absent_input(KEY, Run::Fixture)
}

/// fixm3b1b: a draw command's view at its read position in which one executed definite write produced every byte
/// of the bound colour `surface`'s layer-0 cell, as the attachment's writes publish them.
pub(crate) fn attachment_view<D: ImageDiagnostics>(images: &NativeImages<D>, surface: &Surface) -> (WriterRecorder, WriterView) {
    let cells = images.attachment_cells(surface, (0, 1));
    let [(bytes, ReadVersion::Ordered(resource))] = cells.as_slice() else { panic!("one ordered cell for the bound layer: {cells:?}") };
    let range = GuestRange { base: bytes.start, len: bytes.end - bytes.start };
    let recorder = super::fixm2a2_writers::writer_recorder_for(range, *resource, None);
    let view = recorder.0.read_view(&Unrun::default()).expect("active WhatIf index");
    (recorder, view)
}

/// Another retained cell of the same image (layer 1): a proof naming it names a different consumer.
pub(crate) fn other_cell_input() -> Input {
    attach_t::carried_cover_absent_input((COLOR, 0, 1), Run::Fixture)
}

#[test]
fn fixm3b1_carried_cover_writers() {
    let (batch, expected) = carried_cover_writers();
    let branches: BTreeSet<_> = batch.events().map(|(witness, _, input)| {
        if witness.branch() == "draw.attachment.carried_cover.missing_span" {
            assert_eq!(input, &expected[1], "the unspanned cell is decided on its absent span");
            assert_eq!(witness.outcome(), rdna::seal::Outcome::Fail);
        } else {
            assert_eq!(input, &expected[0], "every spanned witness was decided on the one known producer");
        }
        witness.branch()
    }).collect();
    assert_eq!(branches.len(), 8, "{branches:?}");
}

/// A store holding one colour target at `COLOR` (no device handles) and the surface a draw binds for it, for the
/// attachment LOAD fixtures of the draw lane.
pub(crate) struct AttachmentRig {
    images: Rig,
    pub(crate) surface: Surface,
}

impl AttachmentRig {
    /// `proved`: the cell's contents are initialized in the ledger, so a LOAD of it is proved.
    pub(crate) fn new(proved: bool) -> Self {
        let mut images = Rig(NativeImages::new());
        let mut entry = color_entry();
        entry.samples = 1;
        let surface = Surface {
            base: COLOR, image: entry.image, view: vk::ImageView::null(), format: entry.format,
            extent: vk::Extent3D { width: entry.width, height: entry.height, depth: 1 },
            aspect: vk::ImageAspectFlags::COLOR, image_aspect: vk::ImageAspectFlags::COLOR,
        };
        images.0.surf_insert(COLOR, entry);
        if proved {
            images.0.contents.ledger.initialize_cell(KEY);
        }
        Self { images, surface }
    }

    pub(crate) fn images(&mut self) -> &mut NativeImages {
        &mut self.images.0
    }

    /// The draw command's view at its read position: one earlier executed definite write of the bound cell
    /// (and a later write of `later` strength over it when asked).
    pub(crate) fn writer_view(&self, later: Option<Strength>) -> (WriterRecorder, WriterView) {
        previous_frame(self.images.0.active.surfaces.get(&COLOR).unwrap(), later)
    }

    /// The T input of a LOAD of the bound cell under `view`, built from the fixture's own writer.
    pub(crate) fn expected(&self, view: &WriterView, row: rdna::seal::RowKey<'static>, at: At, specialization: &'static str) -> Input {
        let carried = expected_input(view, self.images.0.active.surfaces.get(&COLOR).unwrap());
        Input {
            row, scenario: attach_t::ATTACHMENT_SCENARIO, class: attach_t::ATTACHMENT_CLASS,
            occurrence: Occurrence { command: at.cmd(), version: at.seq, generation: carried.occurrence.generation },
            specialization,
            ..carried
        }
    }
}
