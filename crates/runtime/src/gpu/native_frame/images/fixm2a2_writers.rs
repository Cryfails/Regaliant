//! Unit fixtures for the image rows whose input is read from the one executed-write index (piece fixm2a2).
//! Every case drives the production function that decides the row, with a replay writer index attached and
//! legal inputs, and records the exact input the decision was made on, so the shared audit can match it.
use super::*;
use super::tests::refill::Arn;
use crate::gpu::native_frame::issue::allwhy::{CollectWithWhatIf, ReplayDiagnostics};
use crate::gpu::native_frame::issue::allwhy::writer_log::{Predication, Resource, Strength, WriterFence, WriterOwner, Extent};
use crate::gpu::native_frame::issue::seam::{Unrun, fakes::{HoleList, OneRun, WriterRecorder}};
use crate::gpu::native_frame::compute::At;
use super::sparse::depth_remap::{self, Incoming, SingleIngest, TileSource};
use rdna::seal::{Input, Occurrence, Provenance, RowKey, Run, WitnessBatch};

type Diagnostics = WithImageWhatIf<NoDiag>;

const BASE: u64 = 0x10000;
const COLOR: vk::Format = vk::Format::R8G8B8A8_UNORM;

/// A recorder whose executed-write index holds one definite write of `resource` over `range` (queue 2, the read is on
/// queue 1: the numeric queue order is deliberately reversed), and a later write of `later` strength over it when asked.
pub(super) fn writer_recorder_for(range: GuestRange, resource: Resource, later: Option<Strength>) -> WriterRecorder {
    let mut frame = CollectWithWhatIf::start(&Default::default(), 0);
    let mut recorder = WriterRecorder::default();
    let unrun = Unrun::default();
    recorder.0.attach(CollectWithWhatIf::collecting(&mut frame));
    let mut publish = |queue, seq, strength| {
        let owner = WriterOwner { at: At { queue, seq, submit: 1, packet: 0 }, opcode: 0x37 };
        recorder.0.command(Some(owner), Predication::Unconditional, &unrun);
        recorder.0.recorded(Some(&unrun)).unwrap().push(Extent::exact(range).unwrap(), strength, resource, None);
    };
    publish(2, 1, Strength::Definite);
    if let Some(strength) = later {
        publish(1, 2, strength);
    }
    recorder.0.finish(true);
    recorder
}

pub(super) fn writer_recorder(range: GuestRange, later: Option<Strength>) -> WriterRecorder {
    writer_recorder_for(range, Resource::Buffer, later)
}

/// Name the class of the next decision of `row`: any other row's decision is not witnessed meanwhile.
pub(super) fn writer_case(diag: &Diagnostics, row: RowKey<'static>, class: &'static str) {
    diag.what_if(|visits| visits.fiximga_fixture(Input {
        row, class, scenario: "ordered_image_writer", run: Run::Fixture,
        occurrence: Occurrence { command: 3, version: 2, generation: 0 },
        provenance: Provenance::Exact { facts: "fixture read operands before writer attribution" },
        device_offer: 0, specialization: "native image decision",
    }));
}

fn finish(images: &NativeImages<Diagnostics>, count: usize) -> (WitnessBatch, Vec<Input>) {
    let mut result = None;
    images.contents.ledger.diagnostics.what_if(|visits| {
        let expected = std::mem::take(&mut visits.writer_fixture_inputs);
        assert_eq!(expected.len(), count, "one witnessed input per case");
        result = Some((visits.take_sealed(), expected));
    });
    result.unwrap()
}

/// A guest run whose bytes the device wrote (`written`), maybe unmapped or non-resident.
struct Dev {
    run: OneRun,
    written: Vec<(u64, u64)>,
    non_resident: bool,
    unmapped: bool,
}

impl Dev {
    fn new(base: u64, len: usize, written: &[GuestRange]) -> Dev {
        Dev { run: OneRun { base, bytes: vec![0; len], save_holes: Vec::new() },
            written: written.iter().map(|r| (r.base, r.base + r.len)).collect(), non_resident: false, unmapped: false }
    }
}

impl Arena for Dev {
    fn locate(&self, r: GuestRange) -> Result<BufRef, &'static str> {
        if self.unmapped { return Err(hole::ARENA_GAP) }
        self.run.locate(r)
    }
    fn read(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        self.run.read(r, out)
    }
    fn save_hole(&self, r: GuestRange) -> Option<&str> {
        self.run.save_hole(r)
    }
    fn gpu_written(&self, r: GuestRange) -> bool {
        self.written.iter().any(|&(a, b)| a < r.base + r.len && r.base < b)
    }
    fn gpu_written_pieces(&self, r: GuestRange) -> Vec<(u64, u64)> {
        self.written.iter().filter(|&&(a, b)| a < r.base + r.len && r.base < b)
            .map(|&(a, b)| (a.max(r.base), b.min(r.base + r.len))).collect()
    }
    fn non_resident(&self, _r: GuestRange) -> bool {
        self.non_resident
    }
}

fn desc(mode: u8) -> detile::SurfaceDesc {
    detile::SurfaceDesc {
        sw_mode: u32::from(mode), format: 56, width: 16, height: 8, levels: 1, slices: 1,
        linear_pitch: (mode == 0).then_some(64),
    }
}

fn layout_for(mode: u8, samples: u32) -> Result<NativeLayout, crate::gpu::native_frame::detile::Refusal> {
    if samples == 1 {
        NativeLayout::new_evidence(&desc(mode), detile::Pipes::NonRbPlus { pipes_log2: 4 })
    } else {
        NativeLayout::for_game_msaa(&desc(mode), samples)
    }
}

fn color_plan(base: u64, mode: u8, samples: u32) -> Plan {
    let d = desc(mode);
    Plan { base, format: COLOR, width: d.width, height: d.height, levels: 1, layers: 1,
        sw_mode: d.sw_mode, cube: false, volume: false, depth: 1, made: Made::Texture,
        layout: layout_for(mode, samples), slice_extent: None, start_hole: None, stencil_hole: false, depth_layout: None,
        stencil_plane: None, view: None, dcc_saved: false, dcc_clear: None, skip_layers: 0, samples, locations: false }
}

/// The creation rows: the voided source, the device route of a linear surface, the device-detiled copy regions and the
/// multisample device input.
pub(crate) fn creation_batch() -> (WitnessBatch, Vec<Input>) {
    use super::create::{DEVICE_ROUTE_ROW, DEVICE_STAGE_COPY_ROW, FILL_VOIDED_ROW, MSAA_DEVICE_INPUT_ROW, MSAA_VOIDED_ROW,
        select_device_stage_copy, select_linear_device_copies, source_voided};

    let mut images = NativeImages::<Diagnostics>::with_diagnostics();
    let mut cases = 0;
    let linear = color_plan(BASE, 0, 1);
    let linear_layout = linear.layout.as_ref().unwrap();
    let range = GuestRange { base: BASE, len: linear_layout.slice_size };
    let mut holes = HoleList::default();

    // The source is voided when every device-written byte was written again by a skipped command.
    for row in [FILL_VOIDED_ROW, MSAA_VOIDED_ROW] {
        let arena = Dev::new(BASE, range.len as usize, &[range]);
        let mut rec = writer_recorder(range, None);
        for (voided, class) in [(false, "current_not_fully_voided"), (true, "unrun_rewrite_over_current")] {
            images.refills.voided = Default::default();
            if voided {
                images.refills.voided.add(range.base, range.base + range.len);
            }
            writer_case(&images.contents.ledger.diagnostics, row, class);
            let io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
            assert_eq!(source_voided(&images, &io, &linear, linear_layout, row), voided);
            cases += 1;
        }
    }
    images.refills.voided = Default::default();

    // A linear surface the device wrote is copied from where it lies; a tiled one is detiled on the device first.
    for (mode, class) in [(0u8, "direct_linear"), (27, "requires_detile")] {
        let plan = color_plan(BASE, mode, 1);
        let layout = plan.layout.as_ref().unwrap();
        let span = GuestRange { base: BASE, len: layout.slice_size };
        let arena = Dev::new(BASE, span.len as usize, &[span]);
        let rec = writer_recorder(span, None);
        writer_case(&images.contents.ledger.diagnostics, DEVICE_ROUTE_ROW, class);
        let copies = select_linear_device_copies(&images.contents.ledger.diagnostics, &rec, &arena, &plan, layout, &BTreeSet::new());
        assert_eq!(copies.is_some(), mode == 0);
        cases += 1;
    }

    // The device-detiled copy regions are recorded only when the detile produced some.
    let stage = (vk::Buffer::null(), vec![Region { width: 16, height: 8, depth: 1, mip: 0, layer: 0, buffer_offset: 0 }]);
    for (stage, class) in [(Some(&stage), "detiled_regions"), (None, "no_regions")] {
        let rec = writer_recorder(range, None);
        writer_case(&images.contents.ledger.diagnostics, DEVICE_STAGE_COPY_ROW, class);
        let chosen = select_device_stage_copy(&images.contents.ledger.diagnostics, &rec, Some(range), stage);
        assert_eq!(chosen.is_some(), stage.is_some());
        cases += 1;
    }

    // The multisample device input: placed, or one of the four named refusals.
    let msaa = color_plan(BASE, 27, 4);
    let msaa_layout = msaa.layout.as_ref().unwrap();
    let ms = msaa_layout.msaa.as_deref().expect("a 4-sample game layout");
    let slice = GuestRange { base: BASE, len: msaa_layout.slice_size };
    let other = BASE + 16;
    for class in ["placed", "two_homes", "nonresident", "unmapped", "geometry"] {
        let mut arena = Dev::new(if class == "geometry" { BASE - 2 } else { BASE }, slice.len as usize + 2, &[slice]);
        arena.non_resident = class == "nonresident";
        arena.unmapped = class == "unmapped";
        if class == "two_homes" {
            // Another image the frame recorded writes into holds the same bytes.
            let layout = layout_for(27, 1).unwrap();
            images.surf_insert(other, super::tests::refill::entry(other, layout, COLOR, Made::Texture, 1, 1));
            images.contents.ledger.recorded.insert((other, 0, 0));
        }
        let mut rec = writer_recorder(slice, None);
        writer_case(&images.contents.ledger.diagnostics, MSAA_DEVICE_INPUT_ROW, class);
        let io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
        let placed = images.msaa_device_input(&io, &msaa, ms, slice, 0);
        assert_eq!(placed.is_ok(), class == "placed", "{class}: {:?}", placed.as_ref().err());
        cases += 1;
        if class == "two_homes" {
            images.surf_remove(&other);
            images.contents.ledger.recorded.remove(&(other, 0, 0));
        }
    }
    finish(&images, cases)
}

/// The depth restore rows: the HTILE rect source, the raw plane bytes check and the saved or device plane source.
pub(crate) fn depth_batch() -> (WitnessBatch, Vec<Input>) {
    use super::depth_layout::depth_restore::{METADATA_RECT_ROW, RESTORE_SOURCE_ROW, SEAL_RAW_SOURCE, select_metadata_rect, select_restore_buffer};

    let mut images = NativeImages::<Diagnostics>::with_diagnostics();
    let range = GuestRange { base: BASE, len: 0x400 };
    let mut holes = HoleList::default();
    let mut cases = 0;

    // The plane's raw bytes are the memory's only while nothing newer, skipped or unreadable stands over them.
    for class in ["current", "skipped_writer", "newer_contents", "unavailable"] {
        let written: &[GuestRange] = if class == "newer_contents" { &[range] } else { &[] };
        let mut arena = Dev::new(BASE, range.len as usize, written);
        arena.non_resident = class == "unavailable";
        images.refills.voided = Default::default();
        if class == "skipped_writer" {
            images.refills.voided.add(range.base, range.base + range.len);
        }
        let mut rec = writer_recorder(range, None);
        writer_case(&images.contents.ledger.diagnostics, SEAL_RAW_SOURCE, class);
        let io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
        assert_eq!(images.raw_restore_source_check(&io, range).is_ok(), class == "current", "{class}");
        cases += 1;
    }
    images.refills.voided = Default::default();

    // Each HTILE rect is expanded raw texels, a clear value, or a tile encoding nothing proves.
    for (source, class) in [
        (TileSource::Expanded, "expanded_rect"), (TileSource::Clear(7), "clear_rect"),
        (TileSource::Unproven(metaclear::name::EXTENT_UNPROVEN), "unproven_rect"),
    ] {
        let rec = writer_recorder(range, None);
        writer_case(&images.contents.ledger.diagnostics, METADATA_RECT_ROW, class);
        let chosen = select_metadata_rect(&images.contents.ledger.diagnostics, &rec, Some(range), source);
        assert_eq!(chosen.is_ok(), class != "unproven_rect");
        cases += 1;
    }

    // The plane comes from a device-written buffer, or from the guest bytes the arena holds.
    for (device, class) in [(true, "device_buffer"), (false, "raw_guest_bytes")] {
        let written: &[GuestRange] = if device { &[range] } else { &[] };
        let arena = Dev::new(BASE, range.len as usize, written);
        let rec = writer_recorder(range, None);
        writer_case(&images.contents.ledger.diagnostics, RESTORE_SOURCE_ROW, class);
        assert_eq!(select_restore_buffer(&images.contents.ledger.diagnostics, &rec, &arena, range), device);
        cases += 1;
    }
    finish(&images, cases)
}

/// The single sample HTILE rows: the pending fill, each region's ingest, the completion and the refused regions.
pub(crate) fn sparse_batch() -> (WitnessBatch, Vec<Input>) {
    use depth_remap::{FORWARD_SINGLE_ROW, HTILE_PENDING_ROW, REFUSED_REGIONS_ROW, SINGLE_INGEST_ROW,
        select_pending_htile, select_refused_regions, select_single_completion, select_single_ingest};

    let images = NativeImages::<Diagnostics>::with_diagnostics();
    let diag = &images.contents.ledger.diagnostics;
    let (lo, per) = (0x10_0000u64, 0x8000u64);
    let range = GuestRange { base: lo, len: per };
    let region = depth_remap::Rectangle { plane: DsPlane::Depth, layer: 0, level: 0, rect: vk::Rect2D::default() };
    let mut cases = 0;

    // A pending fill over none, part or all of the HTILE range.
    for (fill, class) in [(None, "no_fill"), (Some((lo, lo + per / 2)), "partial_fill"), (Some((lo, lo + per)), "whole_fill")] {
        let mut meta = metaclear::Pending::default();
        if let Some((a, b)) = fill {
            meta.add(a, b, 0);
        }
        let rec = writer_recorder(range, None);
        writer_case(diag, HTILE_PENDING_ROW, class);
        assert_eq!(select_pending_htile(diag, &rec, &meta, range), fill.is_some());
        cases += 1;
    }

    // A layer is complete when its regions were all ingested.
    for (refused, class) in [(false, "all_regions_ingested"), (true, "region_refused")] {
        let mut upload = Incoming::default();
        let before = upload.refused.len();
        if refused {
            upload.refused.push((region, metaclear::name::EXTENT_UNPROVEN));
        }
        let rec = writer_recorder(range, None);
        writer_case(diag, FORWARD_SINGLE_ROW, class);
        assert_eq!(select_single_completion(diag, &rec, Some(range), &upload, before), !refused);
        cases += 1;
    }

    // Each region is expanded raw texels, a clear value, or refused.
    for (source, class) in [
        (TileSource::Expanded, "expanded_texels"), (TileSource::Clear(9), "clear_value"),
        (TileSource::Unproven(metaclear::name::EXTENT_UNPROVEN), "unproven_tile"),
    ] {
        let rec = writer_recorder(range, None);
        writer_case(diag, SINGLE_INGEST_ROW, class);
        let how = select_single_ingest(diag, Some(&rec), Some(range), source);
        assert!(match (source, how) {
            (TileSource::Expanded, SingleIngest::Raw) | (TileSource::Clear(_), SingleIngest::Clear(_))
                | (TileSource::Unproven(_), SingleIngest::Refuse(_)) => true,
            _ => false,
        });
        cases += 1;
    }

    // The regions the ingest refused reach the hole sink only when there are some.
    for (refused, class) in [(false, "none_refused"), (true, "regions_refused")] {
        let list = if refused { vec![(region, metaclear::name::EXTENT_UNPROVEN)] } else { Vec::new() };
        let rec = writer_recorder(range, None);
        writer_case(diag, REFUSED_REGIONS_ROW, class);
        assert_eq!(select_refused_regions(diag, &rec, Some(range), list).is_some(), refused);
        cases += 1;
    }
    finish(&images, cases)
}

/// The shared audit over exactly `rows`: every entry of those rows is witnessed by the batch, with no gap.
pub(super) fn audit_rows(batch: WitnessBatch, expected: Vec<Input>, rows: &[RowKey<'static>]) {
    use crate::seal_audit::{AuditMode, Proofs, catalogues, verify};

    let catalogue = catalogues::Catalogue::in_tree(catalogues::runtime_path(), "wifimg").unwrap();
    let wanted = catalogue.catalogue_rows().unwrap().into_iter().filter(|row| rows.contains(&row.key));
    let entries: Vec<_> = catalogue.entries().unwrap().into_iter().filter(|entry| rows.contains(&entry.row)).collect();
    assert!(!entries.is_empty());
    let audit = verify(wanted, &entries, [&batch], AuditMode::Unit { expected: &expected }, &Proofs::default()).unwrap();
    assert_eq!(audit.gap_rows(), 0, "{}", audit.report());
}

#[test]
fn fixm2a2_creation_writer_batch() {
    use super::create::{DEVICE_ROUTE_ROW, DEVICE_STAGE_COPY_ROW, FILL_VOIDED_ROW, MSAA_DEVICE_INPUT_ROW, MSAA_VOIDED_ROW};
    let (batch, expected) = creation_batch();
    audit_rows(batch, expected, &[FILL_VOIDED_ROW, MSAA_VOIDED_ROW, DEVICE_ROUTE_ROW, DEVICE_STAGE_COPY_ROW, MSAA_DEVICE_INPUT_ROW]);
}

#[test]
fn fixm2a2_depth_writer_batch() {
    use super::depth_layout::depth_restore::{METADATA_RECT_ROW, RESTORE_SOURCE_ROW, SEAL_RAW_SOURCE};
    let (batch, expected) = depth_batch();
    audit_rows(batch, expected, &[METADATA_RECT_ROW, RESTORE_SOURCE_ROW, SEAL_RAW_SOURCE]);
}

#[test]
fn fixm2a2_sparse_writer_batch() {
    use depth_remap::{FORWARD_SINGLE_ROW, HTILE_PENDING_ROW, REFUSED_REGIONS_ROW, SINGLE_INGEST_ROW};
    let (batch, expected) = sparse_batch();
    audit_rows(batch, expected, &[FORWARD_SINGLE_ROW, HTILE_PENDING_ROW, REFUSED_REGIONS_ROW, SINGLE_INGEST_ROW]);
}

/// A store whose sparse binder is attached, as the replay attaches it (live's route B): the real spine's bind queue behind the store binder.
pub(crate) fn attach_test_sparse<D: ImageDiagnostics>(images: &mut NativeImages<D>) {
    use super::sparse::feed::SparseLane;
    use super::sparse::host::{HostBinder, LaneBinder, PendingMaps, SharedBinder};
    let spine = crate::gpu::native_frame::submit::global().expect("the sparse fixture needs the submit spine");
    let host: SharedBinder = std::sync::Arc::new(parking_lot::Mutex::new(HostBinder::new(spine)));
    let lane = std::sync::Arc::new(SparseLane::new());
    lane.set_binder(Box::new(LaneBinder(host.clone())));
    images.attach_sparse(Some(host), lane, std::sync::Arc::new(PendingMaps::default()));
}

/// Guest memory inside a partially-resident-texture aperture with nothing unmapped: a target made over it takes the sparse route (live's route B).
pub(crate) struct PrtApron { pub lo: u64, pub hi: u64 }

impl Arena for PrtApron {
    fn locate(&self, _r: GuestRange) -> Result<BufRef, &'static str> { Err("arena_gap") }
    fn read(&self, _r: GuestRange, _out: &mut [u8]) -> Result<(), &'static str> { Err("arena_gap") }
    fn save_hole(&self, _r: GuestRange) -> Option<&str> { None }
    fn prt_region(&self, r: GuestRange) -> bool { r.base < self.hi && self.lo < r.base + r.len }
}

/// The refused branch of the sparse target allocation: a depth target over a PRT aperture whose depth layout proof is absent. The creation names the
/// refusal and makes no image (`draw.target.create_attempt.sparse_layout_refused`).
pub(crate) fn sparse_layout_refused_batch() -> WitnessBatch {
    use rdna::seal::{Evaluation, On};
    let _device = crate::mem::test_state::DEVICE.lock();
    crate::gpu::vk::init().expect("the sparse target fixture needs the Vulkan test device");
    let mut images = NativeImages::new();
    attach_test_sparse(&mut images);
    let layout = NativeLayout::for_game(&SurfaceDesc { sw_mode: 24, format: 14, width: 64, height: 64, levels: 1, slices: 1, linear_pitch: None }).unwrap();
    let bytes = layout.slice_size;
    let base = 0x20_0000u64;
    let plan = Plan {
        base, format: vk::Format::D32_SFLOAT, width: 64, height: 64, layers: 1, levels: 1, samples: 1, sw_mode: 24,
        cube: false, volume: false, depth: 1, made: Made::Texture, layout: Ok(layout), slice_extent: Some(bytes), start_hole: None,
        stencil_hole: false, depth_layout: None, stencil_plane: None, view: None, dcc_saved: false, dcc_clear: None,
        skip_layers: 0, locations: false,
    };
    let ci = vk::ImageCreateInfo::default().usage(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED);
    let arena = PrtApron { lo: base - 0x1_0000, hi: base + 0x10_0000 };
    let mut rec = crate::gpu::native_frame::issue::seam::fakes::NoteRecorder::default();
    let mut holes = HoleList::default();
    let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
    let mut batch = WitnessBatch::default();
    let mut evaluation = Evaluation::<On>::begin(&mut batch, || Input {
        row: super::create::TARGET_CREATE_ATTEMPT_ROW, scenario: "target_create", class: "depth", run: Run::Fixture,
        provenance: Provenance::Device { offer: 0, observation: "native sparse image allocation and initial residency" },
        specialization: "draw_target", occurrence: Occurrence { command: 0, version: 0, generation: 0 }, device_offer: 0,
    });
    let made = images.admit_sparse_target(&mut evaluation, &mut io, &plan, &ci, vk::ImageAspectFlags::DEPTH);
    assert!(matches!(made, sparse::attempt::Made::Refused(_)), "the missing depth proof refuses the sparse target");
    drop(evaluation);
    batch
}
