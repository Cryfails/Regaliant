//! `images/refill.rs`: the cells a buffer, CP, DMA or fill write left the arena newer bytes of, and what serves them (R18 step 2).
//! The plan is pure (no device); the recording is checked on the device by the ignored test at the end.

use super::*;
use ash::vk::Handle;
use crate::gpu::native_frame::detile::GAME_PIPES;
use crate::gpu::native_frame::images::refill as owed;
use crate::gpu::native_frame::issue::arena::Written;
use crate::gpu::native_frame::issue::seam::fakes::{NoteRecorder, OneRun};
use crate::gpu::native_frame::issue::seam::{Hole, HoleSink};
use std::sync::Arc;

const BASE: u64 = 0x10_0000;

#[test]
fn allwhy_completes_only_real_binds_and_recorded_refill_cells() {
    use crate::gpu::native_frame::issue::allwhy::{Evidence, ImageCheck, ImageWork};
    let mut store = NativeImages::<ImageDiagnosticsOn>::with_diagnostics();
    let t = good();
    let works = [
        ImageWork::Texture(t, false), ImageWork::Texture(t, true),
        ImageWork::Target(Some(0)), ImageWork::Target(Some(7)), ImageWork::Target(None),
        ImageWork::Refill(BASE, 0, 0), ImageWork::Refill(BASE, 1, 2),
    ];
    store.note_bind(0, || false, || panic!("a failed bind has no completion"));
    store.stand_note("fixture", BASE, name::SURFACE_ALIAS);
    store.note_bind(0, || true, || panic!("a substitute does not prove strict bind work"));
    store.note_refill(BASE, std::iter::empty);
    assert!(store.contents.ledger.diagnostics.completed.is_empty());
    for work in works[..5].iter().copied() {
        store.note_bind(2, || true, || work);
    }
    store.note_refill(BASE, || [(0, 0), (1, 2)].into_iter());
    assert_eq!(store.contents.ledger.diagnostics.completed.len(), 11);
    assert!(store.contents.ledger.diagnostics.completed.iter().take(5).map(|(work, _)| *work).eq(works[..5].iter().copied()));
    for work in works[5..].iter().copied() {
        for check in [ImageCheck::RefillSource, ImageCheck::RefillStaging, ImageCheck::RefillUpload] {
            assert!(store.contents.ledger.diagnostics.completed.contains(&(work, check)));
        }
    }
    let mut evidence = Evidence::default();
    store.observe_image_writes(1, false, &mut evidence, None);
    assert!(evidence.contains(name::SURFACE_ALIAS));
    assert!(store.contents.ledger.diagnostics.completed.is_empty());
}

#[test]
fn allwhy_carries_only_history_of_the_retained_image_and_keeps_parked_shapes_separate() {
    use crate::gpu::native_frame::compute::At;
    use crate::gpu::native_frame::issue::allwhy::{Evidence, WriterRef};
    // The full begin_frame path enters release_staging even for an empty upload list.
    let _device = crate::mem::test_state::DEVICE.lock();
    crate::gpu::vk::init().expect("initialize Vulkan for begin_frame");
    let mut store = std::mem::ManuallyDrop::new(NativeImages::<ImageDiagnosticsOn>::with_diagnostics());
    let shape = |handle| {
        let mut e = entry(BASE, layout_of(27, 56, 256, 256, 3, 2), vk::Format::R8G8B8A8_UNORM, Made::Texture, 3, 2);
        e.image = vk::Image::from_raw(handle);
        e
    };
    let first = At { queue: 0, submit: 1, seq: 7, packet: 0x100 }.cmd();
    let second = At { queue: 1, submit: 1, seq: 7, packet: 0x100 }.cmd();
    store.surf_insert(BASE, shape(1));
    store.observe_image_frame(6);
    store.set_command(first);
    store.refused_write_levels(BASE, 1, 1, (0, 1));
    let first_rows = store.contents.ledger.take_rows(BASE);
    store.surf_insert(BASE, shape(2));
    store.set_command(second);
    store.refused_write_levels(BASE, 1, 1, (0, 1));
    let second_rows = store.contents.ledger.take_rows(BASE);
    store.surf_insert(BASE, shape(1));
    store.contents.ledger.put_rows(BASE, first_rows);
    assert_eq!(store.observed_refused_writers(BASE, 1, 1, (0, 2)), [first]);
    drop(second_rows); // The shadowed shape is discarded.

    let frame = |frame| FrameStart { frame, changed: Default::default(), prev: Default::default(), memory: Default::default() };
    store.begin_frame(&frame(7));
    store.observe_image_frame(7);
    assert_eq!(store.observed_carried_writers(BASE, 1, 1, (0, 1)), [WriterRef { frame: 6, cmd: first }]);
    assert!(store.observed_carried_writers(BASE, 1, 1, (1, 1)).is_empty());
    store.set_command(first);
    store.contents.ledger.record_command_write(BASE, 1, 1, (0, 1), Must::Nothing);
    store.observe_image_writes(first, true, &mut Evidence::default(), None);
    assert_eq!(store.observed_carried_writers(BASE, 1, 1, (0, 1)).len(), 1);

    store.refused_write_levels(BASE, 1, 1, (1, 1));
    store.surf_insert(BASE, shape(3));
    store.begin_frame(&frame(8));
    assert!(store.observed_carried_writers(BASE, 1, 1, (0, 2)).is_empty());
    store.active.surfaces.clear();
    // Nothing the store held was a device image. Allow the empty store to drop normally.
    drop(std::mem::ManuallyDrop::into_inner(store));
}

struct Sink;
impl HoleSink for Sink {
    fn hole(&mut self, _h: Hole) {}
}

/// An arena of one run of guest memory whose buffer writes carry stamps (as the real arena's).
pub(in crate::gpu::native_frame::images) struct Arn {
    w: Arc<Written>,
    run: OneRun,
}

impl Arn {
    pub(in crate::gpu::native_frame::images) fn new(base: u64, len: usize) -> Arn {
        Arn { w: Arc::new(Written::default()), run: OneRun { base, bytes: vec![0; len], save_holes: Vec::new() } }
    }
    /// The same arena with `r` a hole of the save (`why` names it).
    pub(in crate::gpu::native_frame::images) fn with_save_hole(mut self, r: GuestRange, why: &str) -> Arn {
        self.run.save_holes.push((r, why.to_string()));
        self
    }
    pub(in crate::gpu::native_frame::images) fn record_device_write(&self, range: GuestRange) {
        self.w.add(range.base, range.base + range.len);
    }
}

impl Arena for Arn {
    fn locate(&self, r: GuestRange) -> Result<BufRef, &'static str> {
        self.run.locate(r)
    }
    fn read(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        self.run.read(r, out)
    }
    fn save_hole(&self, r: GuestRange) -> Option<&str> {
        self.run.save_hole(r)
    }
    fn gpu_written(&self, r: GuestRange) -> bool {
        self.w.overlaps(r.base, r.base + r.len)
    }
    fn gpu_written_newer(&self, r: GuestRange, stamp: u64) -> bool {
        self.w.newer_than(r.base, r.base + r.len, stamp)
    }
    fn gpu_written_none_newer(&self, r: GuestRange, stamp: u64) -> bool {
        self.w.none_newer_than(r.base, r.base + r.len, stamp)
    }
    fn gpu_written_newer_pieces(&self, r: GuestRange, stamp: u64) -> Option<Vec<(u64, u64)>> {
        self.w.newer_pieces(r.base, r.base + r.len, stamp)
    }
}

pub(in crate::gpu::native_frame::images) fn layout_of(sw_mode: u32, format: u16, width: u32, height: u32, levels: u32, slices: u32) -> NativeLayout {
    NativeLayout::new_evidence(&SurfaceDesc { sw_mode, format, width, height, levels, slices, linear_pitch: (sw_mode == 0).then(|| width.next_multiple_of(64)) }, GAME_PIPES).expect("layout")
}

/// A surface the store holds at `base`, with no device image (the handles are null).
pub(in crate::gpu::native_frame::images) fn entry(base: u64, layout: NativeLayout, format: vk::Format, made: Made, levels: u32, layers: u32) -> Entry {
    let ss = layout.slice_size;
    let depth = vkformat::is_depth_stencil(format);
    let (width, height) = (layout.mips[0].texel_w, layout.mips[0].texel_h);
    let desc = SurfaceDesc { sw_mode: layout.sw, width, height, levels, slices: layers, format: layout_format(1 << layout.elem_log2).unwrap(), linear_pitch: None };
    let depth_layout = depth.then(|| DepthLayout { depth: Some(depth_layout::PlaneLayout::from_native(base, desc, &layout, 1)), stencil: None, conv: crate::gpu::native_frame::images::depth_formats::DepthConv::Exact });
    Entry {
        cube_ok: false,
        view2d_ok: false,
        sparse: None,
        srgb_pair: None,
        dense: None,
        device_value: Vec::new(),
        image: vk::Image::null(),
        memory: vk::DeviceMemory::null(),
        format,
        width,
        height,
        levels,
        layers,
        sw_mode: layout.sw,
        depth: 1,
        volume: false,
        aspect: if depth { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::COLOR },
        made,
        views: HashMap::new(),
        last: None,
        bound_writer: None,
        pending: Vec::new(),
        deferred: Vec::new(),
        filled: (0, levels - 1),
        metadata: false,
        dcc: false,
        touched: 0,
        native_made: false,
        created_holes: false,
        alias_holes: Default::default(),
        prior_shape_wrote: false,
        stale: false,
        incomplete: false,
        saved_gpu: false,
        range: Some((base, ss * u64::from(layers))),
        slice: Some(ss),
        slice_extent: None,
        stencil: None,
        layout: Ok(layout),
        stencil_hole: false,
        stencil_fill: None,
        stencil_absorbed: false,
        carried: Vec::new(),
        stencil_served: None,
        stencil_tiled: false,
        stencil_sw_mode: 0,
        depth_layout,
        depth_contents: None,
        samples: 1,
        locations: false,
        msaa_storage: false,
        msaa_attach: false,
        feedback: Feedback::No,
    }
}

/// A store holding one colour surface at `base` (RGBA8, mode 27, 512x512, 3 levels, 2 layers: the three levels lie in blocks of their own, so
/// a cell's bytes are its own) and an arena over it.
fn rgba(base: u64) -> (NativeImages, Arn) {
    let layout = layout_of(27, 56, 512, 512, 3, 2);
    let ss = layout.slice_size;
    let mut s = NativeImages::new();
    s.surf_insert(base, entry(base, layout, vk::Format::R8G8B8A8_UNORM, Made::Texture, 3, 2));
    (s, Arn::new(base, 4 * ss as usize))
}

/// The guest bytes of one cell of the store's surface at `base`.
fn span<D: ImageDiagnostics>(s: &NativeImages<D>, base: u64, level: u32, layer: u32) -> (u64, u64) {
    match s.active.surfaces[&base].reach(Some((level, level, (layer, 1)))) {
        Reach::Spans(v) if v.len() == 1 => v[0],
        other => panic!("a cell gives one span, not {other:?}"),
    }
}

fn range(a: u64, b: u64) -> GuestRange {
    GuestRange { base: a, len: b - a }
}

/// A buffer write of `[a, b)` the arena holds (recorded device work wrote it) and the store was told of.
fn write(s: &mut NativeImages, arena: &Arn, a: u64, b: u64) {
    arena.w.add(a, b);
    ImageStore::memory_written(s, range(a, b));
}

fn plan(s: &NativeImages, arena: &Arn, base: u64, levels: (u32, u32), layers: (u32, u32), caps: TransferCaps) -> Result<Option<owed::Plan>, &'static str> {
    s.refill_plan(arena, base, levels, layers, caps, &|| true)
}

fn marked(s: &NativeImages, base: u64) -> Vec<(u32, u32)> {
    s.refills.refill.record(base).map(|r| r.cells().iter().copied().collect()).unwrap_or_default()
}

/// Without any device (the surfaces are made of null handles), a store drops without freeing.
fn done(mut s: NativeImages) {
    s.active.surfaces.clear();
}

#[test]
fn allwhy_refill_observes_compression_and_format_without_changing_the_plan() {
    use crate::gpu::native_frame::issue::allwhy::Evidence;
    let (mut s, arena) = rgba(BASE);
    s.refills.transfer_caps = Some(TransferCaps::default());
    let (lo, hi) = span(&s, BASE, 1, 0);
    let e = s.active.surfaces.get_mut(&BASE).unwrap();
    e.dcc = true;
    e.format = vk::Format::R8_UNORM;
    ImageStore::memory_written(&mut s, range(lo, hi));
    let before = marked(&s, BASE);
    assert!(!before.is_empty());
    let mut evidence = Evidence::default();
    s.observe_refill_view(&arena, BASE, (1, 1), (0, 1), false, &mut evidence);
    // The plan's native stop is the failing rule; the format rule after it is a research line (fixm4tgt).
    assert!(evidence.contains(name::IMAGE_GUEST_BYTES_COMPRESSED));
    assert!(!evidence.contains(name::IMAGE_GUEST_FORMAT));
    assert!(evidence.reason_lines().iter().any(|line| line.starts_with(&format!("research {}: ", name::IMAGE_GUEST_FORMAT))), "{:#?}", evidence.reason_lines());
    assert_eq!(plan(&s, &arena, BASE, (1, 1), (0, 1), TransferCaps::default()).unwrap_err(), name::IMAGE_GUEST_BYTES_COMPRESSED);
    assert_eq!(marked(&s, BASE), before);
    let mut unused = Evidence::default();
    s.observe_refill_view(&arena, BASE + 8, (1, 1), (0, 1), false, &mut unused);
    assert!(!unused.contains(name::IMAGE_GUEST_BYTES_COMPRESSED));
    assert!(!unused.contains(name::IMAGE_GUEST_FORMAT));
    done(s);
}

pub(super) fn wifimg_fence_refill_combines_versions_and_alias_proof_without_mutation(witnesses: &mut crate::gpu::native_frame::issue::allwhy::what_if::wifimg::fence::Witnesses) {
    use crate::gpu::native_frame::issue::allwhy::what_if::wifimg::fence as wf;
    use crate::gpu::native_frame::images::alias::Marks;
    let tex_layout = || layout_of(27, 56, 256, 256, 2, 2);
    for device_len in [0, 8, u64::MAX] {
        let layout = tex_layout();
        let arena = Arn::new(BASE, 2 * layout.slice_size as usize);
        let mut s = NativeImages::<WithImageWhatIf<ImageDiagnosticsOn>>::with_diagnostics();
        s.surf_insert(BASE, entry(BASE, layout, vk::Format::R8G8B8A8_UNORM, Made::Texture, 2, 2));
        s.contents.ledger.record_levels(BASE, 0, 1, (0, 2));
        let (lo, hi) = span(&s, BASE, 1, 0);
        if device_len > 0 {
            arena.w.add(lo, hi.min(lo.saturating_add(device_len)));
        }
        ImageStore::memory_written(&mut s, range(lo, hi));
        let p = s.refill_plan(&arena, BASE, (1, 1), (0, 1), TransferCaps::default(), &|| true).unwrap().unwrap();
        let device = device_len != 0;
        let newer = device_len == u64::MAX;
        assert_eq!(p.cells[0].route, if device { owed::Route::Device } else { owed::Route::Cpu });
        assert_eq!(p.sync.is_empty(), newer);
        assert!(s.refill_plan(&arena, BASE, (0, 0), (1, 1), TransferCaps::default(), &|| true).unwrap().is_none());
        if !newer {
            s.active.surfaces.get_mut(&BASE).unwrap().filled = (1, 1);
            s.contents.ledger.unprove_cell(&(BASE, 0, 0));
            let r = GuestRange { base: BASE, len: hi - lo };
            let mut e = crate::gpu::native_frame::issue::allwhy::Evidence::default();
            s.observe_guest_sync_with::<true>(&arena, r, &mut e, Some(guestsync::RefillSync { target: BASE, alias_only: false }));
        }
        s.active.surfaces.clear();
    }

    for texture in [false, true] {
        let mut s = NativeImages::<WithImageWhatIf<ImageDiagnosticsOn>>::with_diagnostics();
        let made = if texture { Made::Texture } else { Made::Color };
        s.surf_insert(BASE, entry(BASE, tex_layout(), vk::Format::R8G8B8A8_UNORM, made, 2, 2));
        s.apply_marks(BASE, Marks::Cells(BTreeSet::new()));
        assert!(s.active.surfaces[&BASE].pending.is_empty());
        s.apply_marks(BASE, Marks::Cells([(1, 0)].into()));
        assert_eq!(s.active.surfaces[&BASE].pending.len(), usize::from(!texture));
        s.apply_marks(BASE, Marks::Whole);
        assert_eq!(s.active.surfaces[&BASE].pending.len(), usize::from(!texture));
        s.active.surfaces.clear();
    }
}

#[test]
fn a_buffer_write_over_one_texture_level_marks_and_refills_only_that_cell() {
    let (mut s, a) = rgba(BASE);
    let (lo, hi) = span(&s, BASE, 1, 0);
    write(&mut s, &a, lo, hi);
    assert_eq!(marked(&s, BASE), vec![(1, 0)]);
    assert!(!s.refills.refill.record(BASE).unwrap().all());
    let caps = TransferCaps::default();
    // The view that holds the cell owes it, and nothing else: the arena holds every byte of the cell, so no sync comes first.
    let p = plan(&s, &a, BASE, (0, 2), (0, 2), caps).unwrap().expect("a plan");
    assert_eq!(p.cells, vec![owed::Cell { level: 1, layer: 0, window: (lo - BASE, hi - BASE), route: owed::Route::Device }]);
    assert!(p.sync.is_empty());
    // The other levels and the other layer owe nothing.
    assert!(plan(&s, &a, BASE, (0, 0), (0, 2), caps).unwrap().is_none());
    assert!(plan(&s, &a, BASE, (2, 2), (0, 2), caps).unwrap().is_none());
    assert!(plan(&s, &a, BASE, (0, 2), (1, 1), caps).unwrap().is_none());
    assert!(plan(&s, &a, BASE, (1, 1), (0, 1), caps).unwrap().is_some());
    // A CPU-view write (the arena holds no device write of it) is served from the CPU view.
    let (mut t, b) = rgba(BASE);
    ImageStore::memory_written(&mut t, range(lo, hi));
    let p = plan(&t, &b, BASE, (0, 2), (0, 2), caps).unwrap().unwrap();
    assert_eq!(p.cells.iter().map(|c| c.route).collect::<Vec<_>>(), vec![owed::Route::Cpu]);
    done(s);
    done(t);
}

#[test]
fn a_write_over_part_of_a_cell_has_the_images_own_newer_bytes_synced_first() {
    let (mut s, a) = rgba(BASE);
    // The image's own write of every cell, then a buffer write over the first half of one cell.
    s.contents.ledger.record_levels(BASE, 0, 2, (0, 2));
    let (lo, hi) = span(&s, BASE, 1, 0);
    write(&mut s, &a, lo, lo + (hi - lo) / 2);
    let p = plan(&s, &a, BASE, (0, 2), (0, 2), TransferCaps::default()).unwrap().unwrap();
    assert_eq!(p.cells.iter().map(|c| (c.level, c.layer)).collect::<Vec<_>>(), vec![(1, 0)]);
    assert_eq!(p.sync, vec![range(BASE, BASE + s.active.surfaces[&BASE].slice.unwrap())], "the layer's own bytes go to the arena before the whole cell is refilled");
    // The same write before the image's own write: the image's bytes are the newer ones, so the sync puts them in the arena and the refill
    // that follows moves them back unchanged: exact, and the layer is synced as well.
    let (mut t, b) = rgba(BASE);
    write(&mut t, &b, lo, lo + (hi - lo) / 2);
    t.contents.ledger.record_levels(BASE, 0, 2, (0, 2));
    let q = plan(&t, &b, BASE, (0, 2), (0, 2), TransferCaps::default()).unwrap().unwrap();
    assert_eq!(q.sync.len(), 1, "an older buffer write is no reason to leave the image's bytes out of the sync");
    done(s);
    done(t);
}

#[test]
fn alias_refill_checks_only_the_sources_it_uses() {
    let (mut s, arena) = rgba(BASE);
    let (source_base, source_end) = span(&s, BASE, 1, 0);
    let (other_base, layer_end) = span(&s, BASE, 0, 0);
    assert!(source_base < source_end && source_end <= other_base);
    let caps = TransferCaps::default();
    let mut insert = |base| {
        let mut e = entry(base, layout_of(27, 56, 128, 128, 1, 1), vk::Format::R8G8B8A8_UNORM, Made::Texture, 1, 1);
        e.saved_gpu = true;
        let size = e.slice.unwrap();
        s.surf_insert(base, e);
        size
    };
    let size = insert(source_base);
    assert!(source_base + size <= source_end && other_base + insert(other_base) <= layer_end);
    s.contents.ledger.record_levels(BASE, 0, 2, (0, 1));
    s.contents.ledger.initialize_cell((source_base, 0, 0));
    s.alias_owe(source_base, BASE, &[(source_base, source_base + size)], [(1, 0)].into());
    let layer = range(BASE, layer_end);
    // A raw reader still needs all overlapping sources.
    assert_eq!(s.guest_sync_refusal_of(&arena, layer), Some(hole::IMAGE_CONTENTS_UNPROVEN));
    let refill = guestsync::RefillSync { target: BASE, alias_only: true };
    assert!(s.guest_sync_owed_for(&arena, layer, Some(refill)));
    let planned = plan(&s, &arena, BASE, (1, 1), (0, 1), caps).unwrap().unwrap();
    assert_eq!(planned.sync, [layer]);
    assert_eq!(planned.cells.iter().map(|c| (c.level, c.layer)).collect::<Vec<_>>(), [(1, 0)]);

    // A true source still needs proof, and the first refusal is captured only during a dump.
    s.contents.ledger.unprove_cell(&(source_base, 0, 0));
    let refused = |s: &NativeImages| plan(s, &arena, BASE, (1, 1), (0, 1), caps).unwrap_err();
    assert_eq!(refused(&s), hole::IMAGE_CONTENTS_UNPROVEN);
    assert!(s.contents.ledger.checks.borrow().is_empty());
    s.log_writers();
    assert_eq!(refused(&s), hole::IMAGE_CONTENTS_UNPROVEN);
    assert_eq!(refused(&s), hole::IMAGE_CONTENTS_UNPROVEN);
    {
        let rows = s.contents.ledger.checks.borrow();
        let lines = &rows[&BASE];
        assert_eq!(lines.len(), 1);
        let line = &lines[0];
        assert!(line.contains(&format!("source={source_base:#x} layer=0")));
        assert!(line.contains(&format!("{source_base:#x}..{:#x}->{source_base:#x}", source_base + size)));
        assert!(line.contains("L0:Some((\"image_contents_unproven\", 0, false))"));
    }
    let mut evidence = crate::gpu::native_frame::issue::allwhy::Evidence::default();
    assert_eq!(s.observe_guest_sync_with::<true>(&arena, layer, &mut evidence, Some(refill)), Some(hole::IMAGE_CONTENTS_UNPROVEN));

    // A mixed refill still checks other overlapping candidates.
    s.contents.ledger.initialize_cell((source_base, 0, 0));
    s.refills.refill.stale.get_mut(&BASE).unwrap().alias_only.remove(&(1, 0));
    assert_eq!(refused(&s), hole::IMAGE_CONTENTS_UNPROVEN);
    done(s);
}

#[test]
fn a_zero_fill_over_a_bc_image_is_served_from_the_arena_whatever_the_clear_value_rule_says() {
    // BC1 (8 bytes a block): `fill_clear_value` has no value for a compressed format (mem-0047), so the fill was a named hole.
    let layout = layout_of(27, 170, 512, 512, 3, 2);
    let ss = layout.slice_size;
    let mut s = NativeImages::new();
    s.surf_insert(BASE, entry(BASE, layout, vk::Format::BC1_RGBA_UNORM_BLOCK, Made::Texture, 3, 2));
    let a = Arn::new(BASE, 4 * ss as usize);
    let whole = range(BASE, BASE + 2 * ss);
    assert!(fill_clear_value(vk::Format::BC1_RGBA_UNORM_BLOCK, 0).is_err());
    write(&mut s, &a, whole.base, whole.base + whole.len);
    let mut rec = NoteRecorder::default();
    ImageStore::memory_filled(&mut s, &mut Io { arena: &a, rec: &mut rec, holes: &mut Sink }, whole, 0);
    let e = &s.active.surfaces[&BASE];
    assert!(!e.created_holes && e.pending.is_empty() && !e.any_created_holes(), "the fill does not make the image unproven");
    assert!(s.frame_census.fill_lines.iter().any(|l| l.contains("refilled from the arena")), "{:?}", s.frame_census.fill_lines);
    let p = plan(&s, &a, BASE, (0, 2), (0, 2), TransferCaps::default()).unwrap().unwrap();
    assert_eq!(p.cells.len(), 6, "every cell of the surface: 3 levels, 2 layers");
    assert!(p.cells.iter().all(|c| c.route == owed::Route::Device));
    done(s);
}

#[test]
fn a_fill_over_a_float_image_is_served_the_same_whole_and_in_part() {
    // RGBA16F, 8 bytes a texel (guest format 64 is an 8-byte element). An all-ones byte has no exact float clear (mem-0046).
    let layout = layout_of(27, 64, 512, 512, 2, 2);
    let ss = layout.slice_size;
    let mut s = NativeImages::new();
    s.surf_insert(BASE, entry(BASE, layout, vk::Format::R16G16B16A16_SFLOAT, Made::Texture, 2, 2));
    let a = Arn::new(BASE, 4 * ss as usize);
    let whole = range(BASE, BASE + 2 * ss);
    assert_eq!(fill_clear_value(vk::Format::R16G16B16A16_SFLOAT, 0xFF).err(), Some(name::FILL_CLEAR_INEXACT));
    write(&mut s, &a, whole.base, whole.base + whole.len);
    let mut rec = NoteRecorder::default();
    ImageStore::memory_filled(&mut s, &mut Io { arena: &a, rec: &mut rec, holes: &mut Sink }, whole, 0xFF);
    assert!(!s.active.surfaces[&BASE].created_holes);
    assert_eq!(plan(&s, &a, BASE, (0, 1), (0, 2), TransferCaps::default()).unwrap().unwrap().cells.len(), 4, "2 levels, 2 layers");
    // A zero fill over part of a surface (a CP or DMA fill of some bytes of one level): only the cells it met, and no clear.
    let mut t = NativeImages::new();
    let layout = layout_of(27, 64, 512, 512, 2, 2);
    t.surf_insert(BASE, entry(BASE, layout, vk::Format::R16G16B16A16_SFLOAT, Made::Texture, 2, 2));
    let b = Arn::new(BASE, 4 * ss as usize);
    let (lo, hi) = span(&t, BASE, 0, 1);
    write(&mut t, &b, lo, hi);
    ImageStore::memory_filled(&mut t, &mut Io { arena: &b, rec: &mut rec, holes: &mut Sink }, range(lo, hi), 0);
    assert!(rec.0.is_empty(), "no clear of the image was recorded: {:?}", rec.0);
    assert_eq!(marked(&t, BASE), vec![(0, 1)]);
    let p = plan(&t, &b, BASE, (0, 1), (0, 2), TransferCaps::default()).unwrap().unwrap();
    assert_eq!(p.cells.iter().map(|c| (c.level, c.layer)).collect::<Vec<_>>(), vec![(0, 1)]);
    done(s);
    done(t);
}

#[test]
fn a_target_bind_owes_the_cells_of_its_own_slices_and_a_dispatch_write_marks_them_the_same_way() {
    // A colour target of two slices (level 0 only is rendered into): a CP, DMA or dispatch write over slice 1's memory is owed to a bind of
    // slice 1 and to no other bind.
    let layout = layout_of(27, 56, 64, 64, 1, 2);
    let ss = layout.slice_size;
    let mut s = NativeImages::new();
    s.surf_insert(BASE, entry(BASE, layout, vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 2));
    let a = Arn::new(BASE, 3 * ss as usize);
    write(&mut s, &a, BASE + ss + 0x40, BASE + ss + 0x80);
    let caps = TransferCaps::default();
    assert!(plan(&s, &a, BASE, (0, 0), (0, 1), caps).unwrap().is_none(), "the bind of slice 0 owes nothing");
    let p = plan(&s, &a, BASE, (0, 0), (1, 1), caps).unwrap().expect("the bind of slice 1 owes its cell");
    assert_eq!(p.cells.iter().map(|c| (c.level, c.layer)).collect::<Vec<_>>(), vec![(0, 1)]);
    // The bytes written are a part of the cell: the image's own layer is synced first only where the image wrote newer bytes (none here).
    assert!(p.sync.is_empty());
    assert_eq!(plan(&s, &a, BASE, (0, 0), (0, 2), caps).unwrap().unwrap().cells.len(), 1);
    done(s);
}

#[test]
fn a_whole_clear_of_a_cell_leaves_the_arenas_older_bytes_not_owed_it() {
    let (mut s, a) = rgba(BASE);
    let (lo, hi) = span(&s, BASE, 1, 0);
    let (lo2, hi2) = span(&s, BASE, 2, 1);
    write(&mut s, &a, lo, hi);
    write(&mut s, &a, lo2, hi2);
    assert_eq!(marked(&s, BASE), vec![(1, 0), (2, 1)]);
    // A draw proves nothing whole, a rectangle proves part: the arena's bytes are still owed.
    ImageStore::mark_written_cover(&mut s, BASE, 1, 1, (0, 1), Must::Nothing);
    assert_eq!(marked(&s, BASE), vec![(1, 0), (2, 1)]);
    // A clear of exactly that cell wrote every texel of it.
    ImageStore::mark_written_cover(&mut s, BASE, 1, 1, (0, 1), Must::Whole);
    assert_eq!(marked(&s, BASE), vec![(2, 1)]);
    ImageStore::mark_written_cover(&mut s, BASE, 2, 2, (1, 1), Must::Whole);
    assert!(s.refills.refill.record(BASE).is_none() && s.refills.refill.is_idle());
    done(s);
}

#[test]
fn a_depth_plane_write_is_refused_by_name_where_the_device_cannot_take_the_bytes() {
    let depth = |fmt: u16, vkf: vk::Format| {
        let layout = layout_of(27, fmt, 64, 64, 1, 1);
        let ss = layout.slice_size;
        let mut s = NativeImages::new();
        s.surf_insert(BASE, entry(BASE, layout, vkf, Made::Depth, 1, 1));
        let a = Arn::new(BASE, 2 * ss as usize);
        write(&mut s, &a, BASE, BASE + ss);
        (s, a)
    };
    let off = TransferCaps::of_device(false);
    let on = TransferCaps::of_device(true);
    // 32-bit float depth: Vulkan makes values outside [0, 1] poison without VK_EXT_depth_range_unrestricted, and the bytes are not known on the CPU.
    let (s, a) = depth(56, vk::Format::D32_SFLOAT);
    assert_eq!(plan(&s, &a, BASE, (0, 0), (0, 1), off).err(), Some(IMAGE_REFILL_DEPTH_RANGE));
    assert_eq!(plan(&s, &a, BASE, (0, 0), (0, 1), on).unwrap().unwrap().cells.len(), 1, "a device that reports the extension takes the bytes");
    // The made-up report is the only input: the same store and arena at another base give the same answers.
    done(s);
    let (s, a) = depth(56, vk::Format::D32_SFLOAT_S8_UINT);
    assert_eq!(plan(&s, &a, BASE, (0, 0), (0, 1), off).err(), Some(IMAGE_REFILL_DEPTH_RANGE));
    assert!(plan(&s, &a, BASE, (0, 0), (0, 1), on).unwrap().is_some());
    done(s);
    // 16-bit unorm depth lies in [0, 1] whatever the bits: no report is needed.
    let (s, a) = depth(14, vk::Format::D16_UNORM);
    assert_eq!(plan(&s, &a, BASE, (0, 0), (0, 1), off).unwrap().unwrap().cells.len(), 1);
    done(s);
    // A packing no buffer copy of the depth plane defines (24 bit), and a layout whose element is not the depth texel.
    let (s, a) = depth(56, vk::Format::D24_UNORM_S8_UINT);
    assert_eq!(plan(&s, &a, BASE, (0, 0), (0, 1), on).err(), Some(IMAGE_REFILL_DEPTH_PACKING));
    done(s);
    let (s, a) = depth(14, vk::Format::D32_SFLOAT);
    assert_eq!(plan(&s, &a, BASE, (0, 0), (0, 1), on).err(), Some(IMAGE_REFILL_DEPTH_PACKING));
    done(s);
    // Colour is never asked.
    for f in [vk::Format::R8G8B8A8_UNORM, vk::Format::BC7_UNORM_BLOCK, vk::Format::R32_SFLOAT] {
        assert_eq!(owed::depth_refusal(f, 2, off), None);
    }
}

#[test]
fn a_write_over_memory_no_image_holds_and_a_read_of_an_unwritten_cell_record_nothing() {
    let (mut s, a) = rgba(BASE);
    let end = s.active.surfaces[&BASE].range.map(|(b, l)| b + l).unwrap();
    // Before the surface, after it, and a zero-length write: nothing is marked and nothing is owed.
    write(&mut s, &a, BASE - 0x2000, BASE);
    write(&mut s, &a, end, end + 0x4000);
    ImageStore::memory_written(&mut s, GuestRange { base: BASE + 0x100, len: 0 });
    assert!(s.refills.refill.is_idle() && s.refills.refill.counts == [0; 5]);
    assert!(plan(&s, &a, BASE, (0, 2), (0, 2), TransferCaps::default()).unwrap().is_none());
    // A write over one cell: a read of another cell owes nothing, and the store's other surface (a second image) is not touched.
    let (lo, hi) = span(&s, BASE, 0, 0);
    write(&mut s, &a, lo, hi);
    assert_eq!(marked(&s, BASE), vec![(0, 0)]);
    assert!(plan(&s, &a, BASE, (1, 2), (0, 2), TransferCaps::default()).unwrap().is_none());
    // A new frame resets the counts and keeps the marks: the arena still holds the write (`a_mark_of_frame_n_is_owed_in_frame_n_plus_2`).
    s.refills.refill.new_frame();
    s.refill_prune();
    assert!(!s.refills.refill.is_idle() && s.refills.refill.counts == [0; 5]);
    assert_eq!(marked(&s, BASE), vec![(0, 0)]);
    done(s);
}

#[test]
fn nothing_is_keyed_on_an_address_a_save_or_a_hash() {
    // The same shapes and writes at other addresses give the same cells, windows and routes.
    let run = |base: u64| {
        let (mut s, a) = rgba(base);
        let (lo, hi) = span(&s, base, 2, 1);
        write(&mut s, &a, lo, hi);
        let p = plan(&s, &a, base, (0, 2), (0, 2), TransferCaps::default()).unwrap().unwrap();
        let out = (marked(&s, base), p.cells.iter().map(|c| (c.level, c.layer, c.window, c.route)).collect::<Vec<_>>(), p.sync.len());
        done(s);
        out
    };
    let first = run(0x10_0000);
    assert_eq!(first.0, vec![(2, 1)]);
    for base in [0x20_0000u64, 0x10_d000_0000, 0x7f_ffff_0000 - 0x10_0000] {
        assert_eq!(run(base), first, "base {base:#x}");
    }
}

#[test]
fn a_write_across_two_surfaces_marks_each_by_its_own_cells_a_dcc_surface_included() {
    let layout = layout_of(27, 56, 64, 64, 1, 1);
    let ss = layout.slice_size;
    let mut s = NativeImages::new();
    let (b1, b2, b3) = (BASE, BASE + 0x40000, BASE + 0x80000);
    s.surf_insert(b1, entry(b1, layout.clone(), vk::Format::R8G8B8A8_UNORM, Made::Texture, 1, 1));
    s.surf_insert(b2, entry(b2, layout.clone(), vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 1));
    let mut dcc = entry(b3, layout, vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 1);
    dcc.metadata = true;
    s.surf_insert(b3, dcc);
    let a = Arn::new(b1, 0x90000);
    assert!(ss < 0x40000);
    write(&mut s, &a, b1 + ss / 2, b3 + 8);
    assert_eq!(marked(&s, b1), vec![(0, 0)]);
    assert_eq!(marked(&s, b2), vec![(0, 0)]);
    // Its data bytes are the compressor's, not its texels (mem-0051, mem-0052): the write is marked all the same (never silent) and a use of
    // the cell is refused by name where it is made (`a_write_over_a_compressed_surface_...`).
    assert_eq!(marked(&s, b3), vec![(0, 0)]);
    assert_eq!((s.refills.refill.counts[0], s.refills.refill.counts[4]), (3, 1), "three cells marked, one of them of the compressed surface");
    done(s);
}

#[test]
fn an_image_made_again_holds_the_arenas_bytes_and_a_grown_one_keeps_what_it_is_owed() {
    let (mut s, a) = rgba(BASE);
    let (lo, hi) = span(&s, BASE, 1, 0);
    write(&mut s, &a, lo, hi);
    // The image was retired and made again from the arena: its bytes are the arena's.
    s.active.surfaces.get_mut(&BASE).unwrap().image = vk::Image::from_raw(9);
    assert!(!s.refill_current(BASE));
    assert!(s.refills.refill.is_idle());
    // Marked again, then grown (a new image carrying the old layers): the cells stay owed.
    s.active.surfaces.get_mut(&BASE).unwrap().image = vk::Image::from_raw(10);
    write(&mut s, &a, lo, hi);
    s.contents.grown += 1;
    s.active.surfaces.get_mut(&BASE).unwrap().image = vk::Image::from_raw(11);
    assert!(s.refill_current(BASE));
    assert_eq!(marked(&s, BASE), vec![(1, 0)]);
    done(s);
}

#[test]
fn what_the_layout_does_not_give_is_refused_by_name_not_dropped() {
    // No layer stride: the cells of a write are not known, the whole image is marked, and a use of it names the reason.
    let (mut s, a) = rgba(BASE);
    s.active.surfaces.get_mut(&BASE).unwrap().slice = None;
    write(&mut s, &a, BASE, BASE + 0x100);
    assert!(s.refills.refill.record(BASE).unwrap().all());
    assert_eq!(plan(&s, &a, BASE, (0, 0), (0, 1), TransferCaps::default()).err(), Some(name::IMAGE_MEMORY_WRITE_NOT_APPLIED));
    done(s);
    // The kernel cannot run (no device addresses): a cell the device holds is named; a cell the CPU view holds does not need it.
    let (mut s, a) = rgba(BASE);
    let (lo, hi) = span(&s, BASE, 0, 0);
    write(&mut s, &a, lo, hi);
    assert_eq!(s.refill_plan(&a, BASE, (0, 2), (0, 2), TransferCaps::default(), &|| false).err(), Some(name::IMAGE_GPU_DETILE_UNAVAILABLE));
    let (mut t, b) = rgba(BASE);
    ImageStore::memory_written(&mut t, range(lo, hi));
    assert!(t.refill_plan(&b, BASE, (0, 2), (0, 2), TransferCaps::default(), &|| false).unwrap().is_some());
    // A format the layout's element is not (a converted format): named like the buffer readers' sync names it.
    let (mut u, c) = rgba(BASE);
    u.active.surfaces.get_mut(&BASE).unwrap().format = vk::Format::R8_UNORM;
    write(&mut u, &c, lo, hi);
    assert_eq!(plan(&u, &c, BASE, (0, 2), (0, 2), TransferCaps::default()).err(), Some(name::IMAGE_GUEST_FORMAT));
    // An image that became DCC or HTILE after the write is named too (one that was so before it is marked: see below).
    let (mut v, d) = rgba(BASE);
    write(&mut v, &d, lo, hi);
    v.active.surfaces.get_mut(&BASE).unwrap().metadata = true;
    assert_eq!(plan(&v, &d, BASE, (0, 2), (0, 2), TransferCaps::default()).err(), Some(name::IMAGE_GUEST_BYTES_COMPRESSED));
    done(s);
    done(t);
    done(u);
    done(v);
}

/// Needs a device: `cargo test ... a_refilled_cell_equals_the_detiled_arena_bytes_on_the_device -- --ignored`. An image holding one pattern in
/// every (mip, layer) has a buffer write of another over one cell of its memory; `refill_view` records the refill, and after it that cell holds
/// the arena's rows (the same rows `tile_mip` gave the arena) and every other cell still the first pattern, for each layout the kernel takes
/// the test names: nothing outside the written cell moves.
#[test]
#[ignore]
fn a_refilled_cell_equals_the_detiled_arena_bytes_on_the_device() {
    use crate::gpu::native_frame::issue::barrier::VkRecorder;
    crate::gpu::vk::init().unwrap();
    let c = ctx();
    assert!(crate::gpu::native_frame::gpudetile::available());
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC;
    let noise = |n: usize, seed: u64| -> Vec<u8> {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..n).map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 24) as u8
        }).collect()
    };
    struct Dev {
        buf: vk::Buffer,
        w: Arc<Written>,
        total: u64,
    }
    impl Arena for Dev {
        fn locate(&self, r: GuestRange) -> Result<BufRef, &'static str> {
            (r.base >= BASE && r.base + r.len <= BASE + self.total).then(|| BufRef { buffer: self.buf, offset: r.base - BASE, len: r.len }).ok_or("arena_gap")
        }
        fn read(&self, _r: GuestRange, _out: &mut [u8]) -> Result<(), &'static str> {
            Err("desc_gpu_written_load")
        }
        fn save_hole(&self, _r: GuestRange) -> Option<&str> {
            None
        }
        fn gpu_written(&self, r: GuestRange) -> bool {
            self.w.overlaps(r.base, r.base + r.len)
        }
        fn gpu_written_newer(&self, r: GuestRange, stamp: u64) -> bool {
            self.w.newer_than(r.base, r.base + r.len, stamp)
        }
        fn gpu_written_none_newer(&self, r: GuestRange, stamp: u64) -> bool {
            self.w.none_newer_than(r.base, r.base + r.len, stamp)
        }
        fn gpu_written_newer_pieces(&self, r: GuestRange, stamp: u64) -> Option<Vec<(u64, u64)>> {
            self.w.newer_pieces(r.base, r.base + r.len, stamp)
        }
    }
    let mut compared = 0u64;
    // (name, swizzle mode, guest format, Vulkan format, width, height, levels, layers, the cell: level, layer)
    let cases = [
        ("rgba8 mode 27", 27u32, 56u16, vk::Format::R8G8B8A8_UNORM, 100u32, 70u32, 4u32, 2u32, (1u32, 0u32)),
        ("rgba8 mode 27 last", 27, 56, vk::Format::R8G8B8A8_UNORM, 100, 70, 4, 2, (3, 1)),
        ("r16 mode 5", 5, 14, vk::Format::R16_UINT, 130, 77, 5, 1, (2, 0)),
        ("rg32 mode 9", 9, 64, vk::Format::R32G32_UINT, 130, 77, 6, 1, (0, 0)),
        ("rgba8 linear", 0, 56, vk::Format::R8G8B8A8_UNORM, 100, 70, 1, 2, (0, 1)),
        ("bc1 mode 9", 9, 170, vk::Format::BC1_RGBA_UNORM_BLOCK, 130, 77, 5, 1, (1, 0)),
    ];
    for (name, sw, fmt, vkf, w, h, levels, layers, (cl, cy)) in cases {
        let Ok(layout) = NativeLayout::new_evidence(&SurfaceDesc { sw_mode: sw, format: fmt, width: w, height: h, levels, slices: layers, linear_pitch: (sw == 0).then(|| w.next_multiple_of(64)) }, GAME_PIPES) else { continue };
        let ss = layout.slice_size;
        let mips = layout.mips.len() as u32;
        assert_eq!(u64::from(format_table::aspect_bytes(vkf, vk::ImageAspectFlags::COLOR).unwrap()), 1u64 << layout.elem_log2, "{name}: the test's format is the layout's element");
        let mut tight: BTreeMap<(u32, u32), Vec<u8>> = BTreeMap::new();
        for mip in 0..mips {
            for layer in 0..layers {
                let m = &layout.mips[mip as usize];
                tight.insert((mip, layer), noise((m.width as usize * m.height as usize) << layout.elem_log2, 1 + u64::from(mip) * 131 + u64::from(layer) * 17 + u64::from(sw)));
            }
        }
        // The image's first contents, one region per (mip, layer).
        let mut staging = Vec::new();
        let mut regions = Vec::new();
        for mip in 0..mips {
            for layer in 0..layers {
                let at = staging.len().next_multiple_of(16);
                staging.resize(at, 0);
                staging.extend_from_slice(&tight[&(mip, layer)]);
                let m = &layout.mips[mip as usize];
                regions.push(Region { mip, layer, buffer_offset: at as u64, width: m.texel_w, height: m.texel_h, depth: 1 });
            }
        }
        let (sbuf, _, sp) = c.host_buffer(staging.len() as u64 + 16, usage).unwrap();
        unsafe { std::ptr::copy_nonoverlapping(staging.as_ptr(), sp, staging.len()) };
        let ci = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vkf)
            .extent(vk::Extent3D { width: w, height: h, depth: 1 })
            .mip_levels(mips)
            .array_layers(layers)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let image = unsafe { c.device.create_image(&ci, None) }.unwrap();
        let memory = c.alloc(unsafe { c.device.get_image_memory_requirements(image) }, vk::MemoryPropertyFlags::DEVICE_LOCAL).unwrap();
        unsafe { c.device.bind_image_memory(image, memory, 0) }.unwrap();
        // The arena: noise everywhere, and the rows of the new pattern in the guest order over the one cell.
        let total = ss * u64::from(layers);
        let (abuf, _, ap) = c.host_buffer(total + 64, usage).unwrap();
        let mut bytes = noise(total as usize, 77 + u64::from(sw));
        let new_rows = noise(tight[&(cl, cy)].len(), 9001 + u64::from(sw));
        layout.tile_mip(&new_rows, cl as usize, cy, &mut bytes[..(cy as usize + 1) * ss as usize]).expect("tile_mip");
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), ap, bytes.len()) };
        let written = Arc::new(Written::default());
        let mut rec = VkRecorder::new(vec![(abuf, BASE, total + 64)], written.clone()).unwrap();
        let dev = Dev { buf: abuf, w: written, total };
        rec.image_use(image, vk::ImageAspectFlags::COLOR, Use::TransferDst);
        let copies: Vec<vk::BufferImageCopy> = regions
            .iter()
            .map(|r| {
                vk::BufferImageCopy::default()
                    .buffer_offset(r.buffer_offset)
                    .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: r.mip, base_array_layer: r.layer, layer_count: 1 })
                    .image_extent(vk::Extent3D { width: r.width, height: r.height, depth: r.depth })
            })
            .collect();
        unsafe { c.device.cmd_copy_buffer_to_image(rec.cmd(), sbuf, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &copies) };
        let mut s = NativeImages::new();
        let mut e = entry(BASE, layout.clone(), vkf, Made::Texture, mips, layers);
        e.image = image;
        e.memory = memory;
        e.width = w;
        e.height = h;
        s.surf_insert(BASE, e);
        // The buffer write over the cell, and the refill of a view of every cell.
        let (lo, hi) = span(&s, BASE, cl, cy);
        dev.w.add(lo, hi);
        ImageStore::memory_written(&mut s, range(lo, hi));
        assert_eq!(marked(&s, BASE), vec![(cl, cy)], "{name}");
        let mut sink = Sink;
        s.refill_view(&mut Io { arena: &dev, rec: &mut rec, holes: &mut sink }, BASE, (0, mips - 1), (0, layers)).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(s.refills.refill.is_idle(), "{name}: the cell is served once");
        assert_eq!(s.refills.refill.counts[1], 1);
        // Read every cell back.
        rec.image_use(image, vk::ImageAspectFlags::COLOR, Use::TransferSrc);
        let (rbuf, _, rp) = c.host_buffer(staging.len() as u64 + 16, usage).unwrap();
        let back: Vec<vk::BufferImageCopy> = copies.clone();
        unsafe { c.device.cmd_copy_image_to_buffer(rec.cmd(), image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, rbuf, &back) };
        rec.submit_wait().unwrap();
        for r in &regions {
            let want = if (r.mip, r.layer) == (cl, cy) { &new_rows } else { &tight[&(r.mip, r.layer)] };
            let got = unsafe { std::slice::from_raw_parts(rp.add(r.buffer_offset as usize), want.len()) };
            assert!(got == &want[..], "{name}: cell ({}, {}) differs at byte {:?}", r.mip, r.layer, got.iter().zip(want.iter()).position(|(a, b)| a != b));
            compared += want.len() as u64;
        }
        s.active.surfaces.clear();
        unsafe {
            c.wait_idle();
            bindless::destroy_owned_image(&c.device, image);
            c.device.free_memory(memory, None);
        }
    }
    assert!(compared > 100_000, "compared {compared}");
}

/// One frame's start as the store does it for the marks.
fn next_frame(s: &mut NativeImages) {
    s.refills.refill.new_frame();
    s.refill_prune();
}

#[test]
fn a_mark_of_frame_n_is_owed_in_frame_n_plus_2() {
    let (mut s, a) = rgba(BASE);
    let (lo, hi) = span(&s, BASE, 1, 0);
    write(&mut s, &a, lo, hi);
    assert_eq!(s.refills.refill.counts[0], 1);
    // Two frames pass with no read of the cell: the mark and the count of the frame it was made in behave as before.
    next_frame(&mut s);
    next_frame(&mut s);
    assert_eq!(s.refills.refill.counts, [0; 5], "the counts are the frame's own");
    assert_eq!(marked(&s, BASE), vec![(1, 0)], "the debt outlives the frame it was made in");
    // The read of frame N + 2 owes exactly that cell, from the same bytes.
    let p = plan(&s, &a, BASE, (0, 2), (0, 2), TransferCaps::default()).unwrap().expect("a plan");
    assert_eq!(p.cells, vec![owed::Cell { level: 1, layer: 0, window: (lo - BASE, hi - BASE), route: owed::Route::Device }]);
    // A cell written whole by a clear since is not owed; a write after a frame is marked on top of the old mark.
    let (lo2, hi2) = span(&s, BASE, 2, 1);
    write(&mut s, &a, lo2, hi2);
    assert_eq!(marked(&s, BASE), vec![(1, 0), (2, 1)]);
    s.refill_cleared(BASE, 1, 1, (0, 1));
    next_frame(&mut s);
    assert_eq!(marked(&s, BASE), vec![(2, 1)]);
    done(s);
}

#[test]
fn a_replaced_or_destroyed_image_drops_its_marks_at_the_frame_start_and_a_grown_or_parked_one_keeps_them() {
    let (mut s, a) = rgba(BASE);
    let (lo, hi) = span(&s, BASE, 1, 0);
    // Replaced: made again from the arena (another image, no growth since) holds the write already.
    s.active.surfaces.get_mut(&BASE).unwrap().image = vk::Image::from_raw(5);
    write(&mut s, &a, lo, hi);
    s.active.surfaces.get_mut(&BASE).unwrap().image = vk::Image::from_raw(6);
    next_frame(&mut s);
    assert!(s.refills.refill.is_idle(), "a replaced image holds the arena's bytes");
    // Destroyed: the image left the store (retired) with cells owed it.
    s.active.surfaces.get_mut(&BASE).unwrap().image = vk::Image::from_raw(7);
    write(&mut s, &a, lo, hi);
    let gone = s.surf_remove(&BASE).unwrap();
    next_frame(&mut s);
    assert!(s.refills.refill.is_idle(), "an image no longer held owes nothing");
    s.surf_insert(BASE, gone);
    // Grown: the new image carries the old layers, the debt follows it (and stays through the frames after).
    write(&mut s, &a, lo, hi);
    s.contents.grown += 1;
    s.active.surfaces.get_mut(&BASE).unwrap().image = vk::Image::from_raw(8);
    next_frame(&mut s);
    next_frame(&mut s);
    assert_eq!(marked(&s, BASE), vec![(1, 0)]);
    // Parked (another shape took the base for a while): the debt waits for its image.
    let parked = s.surf_remove(&BASE).unwrap();
    s.contents.parked.entry(BASE).or_default().push(Parked { e: parked, rows: Rows::default(), shadowed: false });
    next_frame(&mut s);
    assert_eq!(marked(&s, BASE), vec![(1, 0)]);
    // Unrelated growth elsewhere between two frames does not turn a later replacement into a growth.
    let back = s.contents.parked.get_mut(&BASE).unwrap().pop().unwrap().e;
    s.surf_insert(BASE, back);
    next_frame(&mut s);
    s.contents.grown += 1;
    s.active.surfaces.get_mut(&BASE).unwrap().image = vk::Image::from_raw(9);
    next_frame(&mut s);
    assert_eq!(marked(&s, BASE), vec![(1, 0)], "growth was counted: the old layers were carried");
    s.active.surfaces.get_mut(&BASE).unwrap().image = vk::Image::from_raw(10);
    next_frame(&mut s);
    assert!(s.refills.refill.is_idle(), "no growth since the last frame: it was made again from the arena");
    s.contents.parked.clear();
    done(s);
}

/// A T# of the store's surface at `BASE`: RGBA8, 256x256, three levels, view `base..=last`, `layers` layers (1: type 2D).
fn t_of(base_level: u32, last_level: u32, layers: u32) -> [u32; 8] {
    let mut w = view_tsharp(3, base_level, last_level, layers);
    w[0] = (BASE >> 8) as u32;
    w
}

fn texture_use(tsharp: [u32; 8], write: bool) -> [RefillUse; 1] {
    [RefillUse::Texture { tsharp, write, uses: S }]
}

#[test]
fn a_use_owes_a_refill_only_where_a_cell_of_its_own_view_is_marked() {
    let (mut s, a) = rgba(BASE);
    let (lo, hi) = span(&s, BASE, 1, 0);
    // Nothing marked: no use owes anything, whatever it asks (one emptiness test).
    assert!(!s.refill_owed(&[RefillUse::Target { base: BASE, level: 0, layers: (0, 2) }]));
    assert!(!s.refill_owed(&texture_use(t_of(0, 2, 2), false)));
    write(&mut s, &a, lo, hi);
    assert_eq!(marked(&s, BASE), vec![(1, 0)]);
    // A texture view that holds level 1 of layer 0 owes the cell; one of other levels or of only the other layer does not.
    assert!(s.refill_owed(&texture_use(t_of(1, 1, 2), false)));
    assert!(s.refill_owed(&texture_use(t_of(0, 2, 1), false)));
    assert!(!s.refill_owed(&texture_use(t_of(0, 0, 2), false)), "level 0 only");
    assert!(!s.refill_owed(&texture_use(t_of(2, 2, 2), false)), "level 2 only");
    // A store through a view writes its first level: a view that only reaches the cell with a later level owes nothing for the store.
    assert!(!s.refill_owed(&texture_use(t_of(0, 2, 2), true)));
    assert!(s.refill_owed(&texture_use(t_of(1, 2, 2), true)));
    // A target is level 0 of its slices: the cell at level 1 is not its own; a write over level 0 of layer 1 is.
    assert!(!s.refill_owed(&[RefillUse::Target { base: BASE, level: 0, layers: (0, 2) }]));
    let (lo0, hi0) = span(&s, BASE, 0, 1);
    write(&mut s, &a, lo0, hi0);
    assert!(s.refill_owed(&[RefillUse::Target { base: BASE, level: 0, layers: (1, 1) }]));
    assert!(s.refill_owed(&[RefillUse::Target { base: BASE, level: 0, layers: (0, 2) }]));
    assert!(!s.refill_owed(&[RefillUse::Target { base: BASE, level: 0, layers: (0, 1) }]), "layer 0 level 0 is not marked");
    // Another image's use owes nothing, and a use whose T# does not decode is left to the resolver.
    assert!(!s.refill_owed(&[RefillUse::Target { base: BASE + 0x1000_0000, level: 0, layers: (0, 2) }]));
    assert!(!s.refill_owed(&texture_use([0; 8], false)));
    // A mark whose image was replaced owes nothing to the image held.
    s.active.surfaces.get_mut(&BASE).unwrap().image = vk::Image::from_raw(4);
    assert!(!s.refill_owed(&[RefillUse::Target { base: BASE, level: 0, layers: (0, 2) }]));
    done(s);
}

#[test]
fn the_watch_keeps_the_uses_of_one_resolve_and_stops_when_asked() {
    let (mut s, a) = rgba(BASE);
    let mut sink = Sink;
    let mut rec = NoteRecorder::default();
    // Not watching: nothing is kept.
    s.refill_for_target(&mut Io { arena: &a, rec: &mut rec, holes: &mut sink }, BASE, (0, 2)).unwrap();
    assert!(s.refill_watch_end().is_empty());
    // Watching: the targets and a texture the resolve served are kept, in order, once each use is asked; the list ends with the call.
    s.refill_watch_begin();
    s.refill_for_target(&mut Io { arena: &a, rec: &mut rec, holes: &mut sink }, BASE, (0, 2)).unwrap();
    let words = [BASE as u32, 0, 0, 0, 0, 0, 0, 0];
    s.refill_for_texture(&mut Io { arena: &a, rec: &mut rec, holes: &mut sink }, &words, true, ImageUses::default(), None).unwrap();
    let got = s.refill_watch_end();
    assert_eq!(got, vec![RefillUse::Target { base: BASE, level: 0, layers: (0, 2) }, RefillUse::Texture { tsharp: words, write: true, uses: ImageUses::default() }]);
    s.refill_for_target(&mut Io { arena: &a, rec: &mut rec, holes: &mut sink }, BASE, (0, 2)).unwrap();
    assert!(s.refill_watch_end().is_empty());
    // A new frame stops a watch left on by a refused resolve.
    s.refill_watch_begin();
    next_frame(&mut s);
    s.refill_for_target(&mut Io { arena: &a, rec: &mut rec, holes: &mut sink }, BASE, (0, 2)).unwrap();
    assert!(s.refill_watch_end().is_empty());
    assert!(rec.0.is_empty(), "nothing is owed, nothing is recorded: {:?}", rec.0);
    done(s);
}

// ---------------------------------------------------------------------------------------------
// R18 step 4: every route reaches the check, and what cannot be refilled is refused before any command is recorded
// ---------------------------------------------------------------------------------------------

use crate::gpu::native_frame::bindless::ViewInfo;

/// The guest base of the stencil plane of the depth image `depth_with_plane` holds at `BASE`.
const PLANE: u64 = 0x40_0000;

/// A depth image (D32 and stencil, 64x64) at `BASE` whose stencil plane lies at `PLANE`, and an arena.
fn depth_with_plane() -> (NativeImages, Arn) {
    let layout = layout_of(27, 56, 64, 64, 1, 1);
    let ss = layout.slice_size;
    let mut s = NativeImages::new();
    let mut e = entry(BASE, layout, vk::Format::D32_SFLOAT_S8_UINT, Made::Depth, 1, 1);
    let desc = SurfaceDesc { sw_mode: 5, width: 64, height: 64, levels: 1, slices: 1, format: 1, linear_pitch: None };
    let s_layout = NativeLayout::for_game(&desc).unwrap();
    assert_eq!(s_layout.slice_size, 0x1000);
    let mut proof = e.depth_layout.unwrap();
    proof.stencil = Some(depth_layout::PlaneLayout::from_native(PLANE, desc, &s_layout, 1));
    e.depth_layout = Some(proof);
    e.aspect |= vk::ImageAspectFlags::STENCIL;
    e.stencil = Some((PLANE, 0x1000));
    e.stencil_sw_mode = 5;
    s.surf_insert(BASE, e);
    s.depth_bindings.stencil_of.insert(PLANE, BASE);
    (s, Arn::new(BASE, 2 * ss as usize))
}

/// The T# of the stencil plane (a one-level, one-layer view at the plane's base).
fn plane_t() -> [u32; 8] {
    let mut w = t_of(0, 0, 1);
    w[0] = (PLANE >> 8) as u32;
    w[1] = (w[1] & !(0x1ff << 20)) | (5 << 20);
    w[3] = (w[3] & !(31 << 20)) | (5 << 20);
    w
}

fn view_of(base: u64, levels: (u32, u32), layers: (u32, u32), aspect: vk::ImageAspectFlags) -> ViewInfo {
    ViewInfo { image: vk::Image::null(), base, levels, layers, aspect: aspect.as_raw(), volume: false }
}

#[test]
fn a_write_over_a_stencil_plane_makes_a_use_of_the_plane_owe_the_resolve_again_until_it_is_asked() {
    let (mut s, a) = depth_with_plane();
    // A draw wrote the image (a row of the ledger): the plane is the image's, not the arena's (a plane nothing wrote is served, fixlive6c).
    s.contents.ledger.attempted.insert((BASE, 0));
    s.contents.ledger.stencil.insert((BASE, 0));
    let (mut sink, mut rec) = (Sink, NoteRecorder::default());
    let use_of = texture_use(plane_t(), false);
    assert!(!s.refill_owed(&use_of), "nothing is marked");
    // A write over the depth plane's own bytes marks a cell, not the stencil plane.
    write(&mut s, &a, BASE, BASE + 0x100);
    assert!(s.refills.refill.stencil.is_empty());
    assert!(!s.refill_owed(&use_of));
    // A write over the plane's memory: a group that reads the plane must resolve it again (it is refused or proven there, never read as it was).
    let before = s.refills.refill.epoch;
    write(&mut s, &a, PLANE + 0x10, PLANE + 0x20);
    assert_eq!(s.refills.refill.stencil.iter().copied().collect::<Vec<_>>(), vec![PLANE]);
    assert!(s.refills.refill.epoch > before);
    assert!(s.refill_owed(&use_of));
    // A write past the plane's end marks nothing more.
    let was = s.refills.refill.epoch;
    write(&mut s, &a, PLANE + 0x1000, PLANE + 0x1100);
    assert_eq!(s.refills.refill.epoch, was);
    // The direct refill refuses an unabsorbed stencil write and leaves the mark owed.
    assert_eq!(s.refill_for_texture(&mut Io { arena: &a, rec: &mut rec, holes: &mut sink }, &plane_t(), false, S, None), Err(name::IMAGE_PLANE_BUFFER_WRITE));
    assert!(s.refill_owed(&use_of));
    s.active.surfaces.get_mut(&BASE).unwrap().note_stencil_fill(0xa5);
    s.refill_watch_begin();
    s.refill_for_texture(&mut Io { arena: &a, rec: &mut rec, holes: &mut sink }, &plane_t(), false, S, None).unwrap();
    assert_eq!(s.refill_watch_end(), vec![RefillUse::Texture { tsharp: plane_t(), write: false, uses: S }]);
    assert!(s.refills.refill.stencil.is_empty());
    assert!(!s.refill_owed(&use_of));
    assert!(rec.0.is_empty(), "{:?}", rec.0);
    // A frame start drops the mark of a plane the store no longer holds.
    write(&mut s, &a, PLANE, PLANE + 8);
    assert!(s.refill_owed(&use_of));
    s.depth_bindings.stencil_of.clear();
    next_frame(&mut s);
    assert!(s.refills.refill.stencil.is_empty());
    s.active.surfaces.clear();
}

#[test]
fn a_store_that_holds_no_stencil_plane_marks_none_and_a_write_elsewhere_changes_nothing() {
    let (mut s, a) = rgba(BASE);
    let (lo, hi) = span(&s, BASE, 1, 0);
    write(&mut s, &a, lo, hi);
    assert!(s.refills.refill.stencil.is_empty());
    assert_eq!(marked(&s, BASE), vec![(1, 0)]);
    // A write over no image's memory marks nothing and moves no epoch.
    let epoch = s.refills.refill.epoch;
    write(&mut s, &a, 0x3000_0000, 0x3000_0100);
    assert_eq!(s.refills.refill.epoch, epoch);
    done(s);
}

#[test]
fn a_stencil_plane_a_slot_views_is_refused_by_name_before_any_command_unless_the_image_holds_what_was_written() {
    let (mut s, a) = depth_with_plane();
    // A draw wrote the image (a row of the ledger): the plane is the image's, not the arena's (a plane nothing wrote is served, fixlive6c).
    s.contents.ledger.attempted.insert((BASE, 0));
    s.contents.ledger.stencil.insert((BASE, 0));
    let (mut sink, mut rec) = (Sink, NoteRecorder::default());
    let stencil = view_of(BASE, (0, 1), (0, 1), vk::ImageAspectFlags::STENCIL);
    // Not marked: nothing is asked of the plane.
    assert_eq!(s.refill_for_views(&mut Io { arena: &a, rec: &mut rec, holes: &mut sink }, &[stencil]), Ok(()));
    write(&mut s, &a, PLANE, PLANE + 0x40);
    assert!(s.refill_views_owed_for_test(&[stencil]));
    // A buffer write over the plane that the image's stencil aspect does not hold: the slot's read is refused by the plane's own name.
    assert_eq!(s.refill_for_views(&mut Io { arena: &a, rec: &mut rec, holes: &mut sink }, &[stencil]), Err(name::IMAGE_PLANE_BUFFER_WRITE));
    assert!(rec.0.is_empty(), "{:?}", rec.0);
    assert!(!s.refills.refill.stencil.is_empty(), "a refused resolve is asked again");
    // The image holds what was written (a whole-plane fill its stencil aspect was cleared to): the plane is served and the mark is spent.
    s.active.surfaces.get_mut(&BASE).unwrap().stencil_absorbed = true;
    assert_eq!(s.refill_for_views(&mut Io { arena: &a, rec: &mut rec, holes: &mut sink }, &[stencil]), Ok(()));
    assert!(s.refills.refill.stencil.is_empty());
    assert!(rec.0.is_empty(), "{:?}", rec.0);
    // The same facts the plane's own resolve (`stencil_surface`) asks.
    assert_eq!(super::super::ledger::stencil_plane_refusal(true, false), Some(name::IMAGE_PLANE_BUFFER_WRITE));
    assert_eq!(super::super::ledger::stencil_plane_refusal(true, true), None);
    s.active.surfaces.clear();
}

#[test]
fn refill_slots_accepts_a_plain_stencil_plane_cleared_under_depth_htile() {
    let (mut s, a) = depth_with_plane();
    let (mut sink, mut rec) = (Sink, NoteRecorder::default());
    let stencil = view_of(BASE, (0, 1), (0, 1), vk::ImageAspectFlags::STENCIL);
    let e = s.active.surfaces.get_mut(&BASE).unwrap();
    e.pending = vec![name::TARGET_HTILE.to_string(), name::TARGET_STENCIL.to_string()];
    e.created_holes = true;
    s.note_compression(BASE, true);
    write(&mut s, &a, PLANE, PLANE + 0x1000);
    assert!(s.refill_views_owed_for_test(&[stencil]));
    let clear = s.fill_stencil_planes(PLANE, PLANE + 0x1000);
    assert_eq!(clear, vec![BASE]);
    // Apply the provenance update made by clear_stencil_plane after the Vulkan clear is recorded.
    s.active.surfaces.get_mut(&BASE).unwrap().note_stencil_fill(0xa5);
    assert_eq!(s.active.surfaces[&BASE].pending, vec![name::TARGET_HTILE.to_string()]);
    assert_eq!(s.refill_for_views(&mut Io { arena: &a, rec: &mut rec, holes: &mut sink }, &[stencil]), Ok(()));
    assert!(s.refills.refill.stencil.is_empty());
    write(&mut s, &a, PLANE + 4, PLANE + 8);
    assert!(s.fill_stencil_planes(PLANE + 4, PLANE + 8).is_empty());
    assert_eq!(s.refill_for_views(&mut Io { arena: &a, rec: &mut rec, holes: &mut sink }, &[stencil]), Err(name::IMAGE_PLANE_BUFFER_WRITE));
    assert!(rec.0.is_empty(), "{:?}", rec.0);
    done(s);
}

#[test]
fn stencil_fill_checks_the_recording_family_for_every_sample_count() {
    use issue::barrier::{Initialize, Subresources};
    use issue::seam::fakes::HoleList;
    use crate::gpu::native_frame::submit::family::graphics_for_slot;

    #[derive(Default)]
    struct ClearRecorder {
        graphics: bool,
        have_command_buffer: bool,
        transfer_dst: bool,
        initialized: Option<Initialize>,
        cleared: Option<(vk::ImageSubresourceRange, u32)>,
    }

    impl Recorder for ClearRecorder {
        fn graphics_queue(&self) -> bool { self.graphics }
        fn image_initialize(&mut self, _: vk::Image, aspect: vk::ImageAspectFlags, init: Initialize) {
            assert!(self.graphics);
            assert_eq!(aspect, vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL);
            assert!(self.initialized.replace(init).is_none());
        }
        fn cmd(&mut self) -> vk::CommandBuffer {
            assert!(self.graphics);
            assert_ne!(self.transfer_dst, self.initialized.is_some());
            if self.have_command_buffer { vk::CommandBuffer::from_raw(1) } else { vk::CommandBuffer::null() }
        }
        fn image_use(&mut self, _: vk::Image, aspect: vk::ImageAspectFlags, usage: Use) {
            assert!(self.graphics);
            assert_eq!(aspect, vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL);
            assert_eq!(usage, Use::TransferDst);
            assert!(!std::mem::replace(&mut self.transfer_dst, true));
        }
        fn clear_depth_stencil_image(&mut self, cmd: vk::CommandBuffer, _: vk::Image, range: vk::ImageSubresourceRange, value: vk::ClearDepthStencilValue) {
            assert!(self.graphics);
            assert_eq!(cmd, vk::CommandBuffer::from_raw(1));
            assert!(self.cleared.replace((range, value.stencil)).is_none());
        }
        fn buffer_use(&mut self, _: BufRef, _: Use) { unreachable!() }
        fn cp_write(&mut self, _: BufRef, _: &[u32]) -> Result<(), &'static str> { unreachable!() }
        fn cp_copy(&mut self, _: BufRef, _: BufRef) -> Result<(), &'static str> { unreachable!() }
        fn cp_fill(&mut self, _: BufRef, _: u32) -> Result<(), &'static str> { unreachable!() }
        fn read_back(&mut self, _: BufRef, _: &mut [u8]) -> Result<(), &'static str> { unreachable!() }
    }

    let report = [
        vk::QueueFamilyProperties { queue_flags: vk::QueueFlags::COMPUTE, queue_count: 1, ..Default::default() },
        vk::QueueFamilyProperties { queue_flags: vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE, queue_count: 1, ..Default::default() },
    ];
    let stencil = vk::ImageAspectFlags::STENCIL;
    let full_plane = Subresources { mip: 0, levels: 1, layer: 0, layers: 1 };
    // DB_Z_INFO.NUM_SAMPLES defines 1, 2, 4 and 8. Each case holds the
    // actual per-sample plane layout, including a plain stencil under HTILE.
    for samples in [1, 2, 4, 8] {
        let t = TargetSpec {
            base: BASE, format: vk::Format::D32_SFLOAT_S8_UINT, width: 64, height: 64, layers: 1, slice: 0, slice_count: 1,
            sw_mode: 24, compressed: true, stencil: true, stencil_base: PLANE, stencil_tiled: false, stencil_sw_mode: 24, samples, mip: 0, levels: 1, form: ColorForm::Plain, conv: crate::gpu::native_frame::images::depth_formats::DepthConv::Exact,
        };
        let mut regs = Regs::new();
        set(&mut regs, 0x28014, (0x80_0000 >> 8) as u32);
        set(&mut regs, 0x28044, (1 << 29) | (t.stencil_sw_mode << 4) | 1);
        set(&mut regs, 0x28ABC, 1 << 18);
        let plane = stencil_bytes(&t, ctx_reg(&regs, 0x28044), PLANE).unwrap();
        let proof = DepthLayout::for_target(&t, Some(&htile_bind(&regs, &t)), Some(plane)).unwrap();
        let desc = target_desc(&t, true).unwrap();
        let layout = if samples == 1 { NativeLayout::for_game(&desc) } else { NativeLayout::for_game_msaa(&desc, samples) }.unwrap();
        let arena = Arn::new(BASE, 2 * layout.slice_size as usize);
        let mut e = entry(BASE, layout, t.format, Made::Depth, 1, 1);
        e.samples = samples;
        e.stencil = Some((plane.base, plane.len));
        e.stencil_sw_mode = t.stencil_sw_mode;
        e.depth_layout = Some(proof);
        e.note_stencil_fill(0x11);
        let mut store = NativeImages::new();
        store.surf_insert(BASE, e);
        store.depth_bindings.stencil_of.insert(PLANE, BASE);
        store.note_compression(BASE, true);
        let fill = |store: &mut NativeImages, rec: &mut ClearRecorder, holes: &mut HoleList| {
            ImageStore::memory_filled(store, &mut Io { arena: &arena, rec, holes }, plane, 0x5a);
        };
        let mut holes = HoleList::default();
        let mut rec = ClearRecorder { graphics: graphics_for_slot(&report, 1, 1, Some(0)), ..Default::default() };
        fill(&mut store, &mut rec, &mut holes);
        assert!(holes.0.is_empty(), "an image without a stencil aspect changes nothing");
        assert!(store.active.surfaces[&BASE].stencil_absorbed);

        store.active.surfaces.get_mut(&BASE).unwrap().aspect |= stencil;
        fill(&mut store, &mut rec, &mut holes);
        let entry = &store.active.surfaces[&BASE];
        assert_eq!(entry.stencil_fill, Some(0x11), "the old image was kept");
        assert!(!entry.stencil_absorbed && entry.stencil_hole && entry.created_holes);
        assert_eq!(entry.pending, [name::TARGET_STENCIL]);
        assert!(!rec.transfer_dst && rec.initialized.is_none() && rec.cleared.is_none());
        assert_eq!(holes.0.len(), 1);
        let why = if samples == 1 { name::IMAGE_STENCIL_CLEAR_QUEUE } else { name::IMAGE_MSAA_STENCIL_CLEAR_QUEUE };
        assert_eq!(holes.0[0].name, why);

        let graphics = graphics_for_slot(&report, 0, 1, Some(0));
        let mut rec = ClearRecorder { graphics, ..Default::default() };
        fill(&mut store, &mut rec, &mut holes);
        assert!(rec.cleared.is_none());
        assert_eq!(store.active.surfaces[&BASE].stencil_fill, Some(0x11), "a failed recording cannot claim the fill");

        // A game compute slot sharing the main Vulkan family can record the same clear.
        let graphics = graphics_for_slot(&report, 1, 1, None);
        let mut rec = ClearRecorder { graphics, have_command_buffer: true, ..Default::default() };
        fill(&mut store, &mut rec, &mut holes);
        assert_eq!(rec.transfer_dst, samples == 1);
        assert_eq!(rec.initialized, (samples > 1).then_some(Initialize { range: full_plane, aspects: stencil }));
        let (recorded_range, recorded_byte) = rec.cleared.unwrap();
        assert_eq!(recorded_range.aspect_mask, stencil);
        assert_eq!(Subresources::of(recorded_range), full_plane);
        assert_eq!(recorded_byte, 0x5a);
        assert_eq!(holes.0.len(), 1);
        assert_eq!(store.active.surfaces[&BASE].stencil_fill, Some(0x5a));
        assert!(store.active.surfaces[&BASE].stencil_absorbed);
        assert!(store.active.surfaces[&BASE].pending.is_empty());
        done(store);
    }
}

#[test]
fn a_stencil_descriptor_cannot_mark_the_depth_entry_compressed() {
    let (mut s, a) = depth_with_plane();
    let (mut sink, mut rec) = (Sink, NoteRecorder::default());
    let plain = plane_t();
    let mut compressed = plain;
    compressed[6] |= DCC_ENABLE;
    assert_eq!(s.note_texture_compression(&plain), Ok(()));
    for storage in [false, true] {
        let mut io = Io { arena: &a, rec: &mut rec, holes: &mut sink };
        assert_eq!(s.texture(&mut io, &compressed, storage), Err(name::TEXTURE_STENCIL_COMPRESSION_ON_PLAIN_PLANE));
    }
    assert!(!s.active.surfaces[&BASE].compressed());
    s.active.surfaces.get_mut(&BASE).unwrap().stencil_tiled = true;
    assert_eq!(s.note_texture_compression(&plain), Ok(()));
    assert_eq!(s.note_texture_compression(&compressed), Ok(()));
    assert!(!s.active.surfaces[&BASE].compressed());
    s.note_compression(BASE, true);
    assert!(s.active.surfaces[&BASE].compressed(), "a depth bind still marks depth HTILE");
    assert!(rec.0.is_empty(), "{:?}", rec.0);
    done(s);
}

#[test]
fn a_cell_a_slots_view_holds_is_reached_by_the_check_a_cell_it_does_not_hold_is_not() {
    // A depth cell on a device without the extension cannot be refilled: the use is refused by that name, with no command recorded.
    let layout = layout_of(27, 56, 64, 64, 1, 1);
    let ss = layout.slice_size;
    let mut s = NativeImages::new();
    s.surf_insert(BASE, entry(BASE, layout, vk::Format::D32_SFLOAT, Made::Depth, 1, 1));
    s.refills.transfer_caps = Some(TransferCaps::of_device(false));
    let a = Arn::new(BASE, 2 * ss as usize);
    let (mut sink, mut rec) = (Sink, NoteRecorder::default());
    let depth = view_of(BASE, (0, 1), (0, 1), vk::ImageAspectFlags::DEPTH);
    let other = view_of(BASE + 0x1000_0000, (0, 1), (0, 1), vk::ImageAspectFlags::COLOR);
    // Nothing marked: no walk, no command, the group's list has the use at the epoch the marks stood at.
    s.refill_watch_begin();
    assert_eq!(s.refill_for_views(&mut Io { arena: &a, rec: &mut rec, holes: &mut sink }, &[depth, other]), Ok(()));
    assert_eq!(s.refill_watch_end(), vec![RefillUse::Slots { epoch: s.refills.refill.epoch }]);
    let epoch = s.refills.refill.epoch;
    write(&mut s, &a, BASE, BASE + ss);
    // The view of another image owes nothing; the view that holds the cell is refused by name before anything is recorded.
    assert_eq!(s.refill_for_views(&mut Io { arena: &a, rec: &mut rec, holes: &mut sink }, &[other]), Ok(()));
    assert_eq!(s.refill_for_views(&mut Io { arena: &a, rec: &mut rec, holes: &mut sink }, &[other, depth, depth]), Err(IMAGE_REFILL_DEPTH_RANGE));
    assert!(rec.0.is_empty(), "{:?}", rec.0);
    // The group that resolved at `epoch` is owed again by the write; one that resolved after it is not.
    let calls = std::cell::Cell::new(0u32);
    let views = || {
        calls.set(calls.get() + 1);
        vec![other, depth]
    };
    assert!(s.refill_slots_owed_of(epoch, &views));
    assert!(s.refill_slots_owed_of(epoch, &views), "asked again at the same epoch: the walk's answer is kept");
    assert_eq!(calls.get(), 1);
    assert!(!s.refill_slots_owed_of(s.refills.refill.epoch, &views), "nothing was marked since");
    assert_eq!(calls.get(), 1, "no walk when nothing was marked since");
    // Slots of images the marks do not reach owe nothing.
    // (Each walk is of its own store: the answer of a store is kept for its epoch.)
    let owed_in = |v: ViewInfo| {
        let (mut t, b) = rgba(BASE);
        let (lo, hi) = span(&t, BASE, 1, 0);
        write(&mut t, &b, lo, hi);
        let r = t.refill_slots_owed_of(0, &|| vec![v]);
        done(t);
        r
    };
    assert!(!owed_in(other));
    assert!(owed_in(view_of(BASE, (0, 3), (0, 2), vk::ImageAspectFlags::COLOR)));
    assert!(!owed_in(view_of(BASE, (2, 1), (0, 2), vk::ImageAspectFlags::COLOR)), "level 2 only: the cell is level 1");
    // The uses the draw lane keeps: a Slots use at the current epoch is not owed, the production walk (no table here) finds no view.
    assert!(!s.refill_owed(&[RefillUse::Slots { epoch: s.refills.refill.epoch }]));
    s.active.surfaces.clear();
}

#[test]
fn a_texture_use_whatever_its_route_is_refused_by_the_refills_name_before_any_command() {
    // `texture_used` is the one entry of the draw lane's sampled, storage and table uses and of the compute lane's image, storage and table
    // uses: a stale depth cell the device cannot take ends the use there, before the surface is resolved and before anything is recorded.
    let layout = layout_of(27, 56, 256, 256, 3, 2);
    let ss = layout.slice_size;
    let mut s = NativeImages::new();
    s.surf_insert(BASE, entry(BASE, layout, vk::Format::D32_SFLOAT, Made::Depth, 3, 2));
    s.refills.transfer_caps = Some(TransferCaps::of_device(false));
    let a = Arn::new(BASE, 4 * ss as usize);
    let (mut sink, mut rec) = (Sink, NoteRecorder::default());
    let (lo, hi) = span(&s, BASE, 1, 0);
    write(&mut s, &a, lo, hi);
    let mismatched = ImageStore::texture_used(&mut s, &mut Io { arena: &a, rec: &mut rec, holes: &mut sink }, &t_of(1, 1, 1), false, S).err();
    let mut matching = t_of(1, 1, 1);
    // The held D32 plane takes an R32_SFLOAT view (T# code 22), not RGBA8.
    matching[1] = (matching[1] & !(0x1ff << 20)) | (22 << 20);
    matching[3] = (matching[3] & !(0x1f << 20)) | (27 << 20);
    let got = [false, true].map(|write_use| {
        ImageStore::texture_used(&mut s, &mut Io { arena: &a, rec: &mut rec, holes: &mut sink }, &matching, write_use, S).err()
    });
    // A view of the cell's other level owes nothing: the refill check passes it on (the resolver, which needs a device, is next).
    let other = s.refill_view(&mut Io { arena: &a, rec: &mut rec, holes: &mut sink }, BASE, (2, 2), (0, 1));
    // These entries own no Vulkan handles. Disarm the store before an
    // assertion can unwind into the real device destructor.
    done(s);
    assert_eq!(mismatched, Some(IMAGE_REFILL_DEPTH_RANGE), "a distinct shape still cannot use pending raw bytes of an unproved depth refill");
    assert_eq!(got, [Some(IMAGE_REFILL_DEPTH_RANGE); 2]);
    assert_eq!(other, Ok(()));
    assert!(rec.0.is_empty(), "{:?}", rec.0);
}

#[test]
fn a_cell_of_an_image_that_became_dcc_or_htile_after_the_write_is_refused_by_name_before_any_command() {
    let (mut s, a) = rgba(BASE);
    s.refills.transfer_caps = Some(TransferCaps::default());
    let (mut sink, mut rec) = (Sink, NoteRecorder::default());
    let (lo, hi) = span(&s, BASE, 1, 0);
    write(&mut s, &a, lo, hi);
    s.active.surfaces.get_mut(&BASE).unwrap().metadata = true;
    // The group that holds the image is owed the resolve again (a marked cell, whatever serving it meets); the resolve is refused by name.
    assert!(s.refill_owed(&texture_use(t_of(1, 1, 1), false)));
    assert_eq!(s.refill_view(&mut Io { arena: &a, rec: &mut rec, holes: &mut sink }, BASE, (1, 1), (0, 1)), Err(name::IMAGE_GUEST_BYTES_COMPRESSED));
    assert!(rec.0.is_empty(), "{:?}", rec.0);
    done(s);
}

/// A store holding one surface at `BASE` (as `rgba`) with DCC or HTILE on.
fn compressed(depth: bool) -> (NativeImages, Arn) {
    let layout = layout_of(27, 56, 512, 512, 3, 2);
    let ss = layout.slice_size;
    let mut s = NativeImages::new();
    let (format, made) = if depth { (vk::Format::D32_SFLOAT, Made::Depth) } else { (vk::Format::R8G8B8A8_UNORM, Made::Color) };
    let mut e = entry(BASE, layout, format, made, 3, 2);
    e.metadata = true;
    s.surf_insert(BASE, e);
    s.refills.transfer_caps = Some(TransferCaps::default());
    (s, Arn::new(BASE, 4 * ss as usize))
}

#[test]
fn a_write_over_a_compressed_surface_after_its_group_began_ends_the_group_and_the_reading_use_is_refused_by_name() {
    // Colour with DCC and depth with HTILE: the same rule, whatever the surface's format, and for a buffer (device) or a CP (CPU) write alike.
    for depth in [false, true] {
        let (mut s, a) = compressed(depth);
        let (mut sink, mut rec) = (Sink, NoteRecorder::default());
        // The group began: it resolved the target and a texture view of the surface while nothing was marked, and watched both uses.
        s.refill_watch_begin();
        assert_eq!(s.refill_for_target(&mut Io { arena: &a, rec: &mut rec, holes: &mut sink }, BASE, (0, 2)), Ok(()));
        assert_eq!(s.refill_for_texture(&mut Io { arena: &a, rec: &mut rec, holes: &mut sink }, &t_of(0, 2, 2), false, S, None), Ok(()));
        let uses = s.refill_watch_end();
        assert_eq!(uses.len(), 2);
        assert!(!s.refill_owed(&uses), "nothing was written since");
        // A recorded write over the data of level 1 of layer 0 after the group began: the group is owed the resolve again.
        let (lo, hi) = span(&s, BASE, 1, 0);
        write(&mut s, &a, lo, hi);
        assert_eq!(marked(&s, BASE), vec![(1, 0)]);
        assert_eq!((s.refills.refill.counts[0], s.refills.refill.counts[4]), (1, 1));
        assert!(s.refill_owed(&uses[1..]), "the texture view holds the written cell");
        assert!(!s.refill_owed(&uses[..1]), "a target is level 0: the written cell is not its own");
        // The resolve that follows is refused by the name of what cannot be given, whatever its route, before any command is recorded.
        for write_use in [false, true] {
            let got = s.refill_for_texture(&mut Io { arena: &a, rec: &mut rec, holes: &mut sink }, &t_of(1, 1, 1), write_use, S, None);
            assert_eq!(got, Err(name::IMAGE_GUEST_BYTES_COMPRESSED), "depth {depth} write {write_use}");
        }
        assert_eq!(s.refill_view(&mut Io { arena: &a, rec: &mut rec, holes: &mut sink }, BASE, (0, 2), (0, 2)), Err(name::IMAGE_GUEST_BYTES_COMPRESSED));
        assert!(rec.0.is_empty(), "{:?}", rec.0);
        // A use that does not reach the written cell is not refused (level 2; layer 1 of level 1), and the mark stays.
        assert_eq!(s.refill_view(&mut Io { arena: &a, rec: &mut rec, holes: &mut sink }, BASE, (2, 2), (0, 2)), Ok(()));
        assert_eq!(s.refill_view(&mut Io { arena: &a, rec: &mut rec, holes: &mut sink }, BASE, (1, 1), (1, 1)), Ok(()));
        assert_eq!(marked(&s, BASE), vec![(1, 0)]);
        // The CPU route (a CP write the arena's device copy does not hold) is refused the same: the bytes are not the image's texels.
        let (mut t, b) = compressed(depth);
        let (lo, hi) = span(&t, BASE, 0, 1);
        ImageStore::memory_written(&mut t, range(lo, hi));
        assert_eq!(t.refill_view(&mut Io { arena: &b, rec: &mut rec, holes: &mut sink }, BASE, (0, 0), (0, 2)), Err(name::IMAGE_GUEST_BYTES_COMPRESSED));
        assert!(t.refill_owed(&[RefillUse::Target { base: BASE, level: 0, layers: (1, 1) }]));
        done(s);
        done(t);
    }
}

#[test]
fn a_write_over_a_compressed_surface_whose_cells_the_layout_does_not_give_marks_it_whole_and_is_refused_by_the_same_name() {
    let (mut s, a) = compressed(false);
    s.active.surfaces.get_mut(&BASE).unwrap().slice = None;
    write(&mut s, &a, BASE, BASE + 0x100);
    assert!(s.refills.refill.record(BASE).unwrap().all());
    assert_eq!(s.refills.refill.counts[4], 1);
    // The metadata is named before the layout is asked for: the layout's own name does not hide it.
    assert_eq!(plan(&s, &a, BASE, (0, 2), (0, 2), TransferCaps::default()).err(), Some(name::IMAGE_GUEST_BYTES_COMPRESSED));
    done(s);
}

#[test]
fn a_skipped_writer_after_a_buffer_write_ends_the_arena_debt_of_its_colour_cells() {
    // pm11gi-meta77 L2378..L2383: a fill over a DCC image's data, then its own storage writer skipped (q40#418): the reader q40#434 was
    // refused `image_guest_bytes_compressed`, naming the bytes, not the writer. On a plain surface the same refill was planned and
    // `refill_served` cleared the refused row: the reader got the bytes from before the skipped writer.
    for dcc in [false, true] {
        let (mut s, a) = if dcc { compressed(false) } else { rgba(BASE) };
        s.refills.transfer_caps = Some(TransferCaps::default());
        let ((lo, hi), (lo1, hi1)) = (span(&s, BASE, 1, 0), span(&s, BASE, 1, 1));
        write(&mut s, &a, lo, hi);
        write(&mut s, &a, lo1, hi1);
        assert_eq!(marked(&s, BASE), vec![(1, 0), (1, 1)], "dcc {dcc}");
        ImageStore::refused_write_levels(&mut s, BASE, 1, 1, (0, 1));
        // The refused row names the read of layer 0; the arena owes it nothing. Layer 1, which the writer did not reach, stays owed.
        assert_eq!(marked(&s, BASE), vec![(1, 1)], "dcc {dcc}");
        assert!(s.contents.ledger.refused.contains(&(BASE, 1, 0)));
        assert!(matches!(plan(&s, &a, BASE, (1, 1), (0, 1), TransferCaps::default()), Ok(None)), "dcc {dcc}");
        let owed = plan(&s, &a, BASE, (1, 1), (1, 1), TransferCaps::default());
        if dcc { assert_eq!(owed.err(), Some(name::IMAGE_GUEST_BYTES_COMPRESSED)); } else { assert!(matches!(owed, Ok(Some(_)))); }
        // A buffer write after the skipped writer is newer than it: owed again, as any write over the cell.
        write(&mut s, &a, lo, hi);
        assert_eq!(marked(&s, BASE), vec![(1, 0), (1, 1)], "dcc {dcc}");
        done(s);
    }
    // A depth plane keeps its debt (its raw reads and stencil rows are the plane rules').
    let (mut t, b) = compressed(true);
    let (lo, hi) = span(&t, BASE, 1, 0);
    write(&mut t, &b, lo, hi);
    ImageStore::refused_write_levels(&mut t, BASE, 1, 1, (0, 1));
    assert_eq!(marked(&t, BASE), vec![(1, 0)]);
    done(t);
}

#[test]
fn a_compressed_surface_a_write_does_not_reach_or_a_clear_covered_whole_owes_nothing() {
    let (mut s, a) = compressed(false);
    let end = s.active.surfaces[&BASE].range.map(|(b, l)| b + l).unwrap();
    // Before the surface, after it, a zero-length write: nothing is marked and nothing is owed (the metadata's own bytes lie elsewhere).
    write(&mut s, &a, BASE - 0x2000, BASE);
    write(&mut s, &a, end, end + 0x4000);
    ImageStore::memory_written(&mut s, GuestRange { base: BASE + 0x100, len: 0 });
    assert!(s.refills.refill.is_idle() && s.refills.refill.counts == [0; 5]);
    let (mut sink, mut rec) = (Sink, NoteRecorder::default());
    assert_eq!(s.refill_view(&mut Io { arena: &a, rec: &mut rec, holes: &mut sink }, BASE, (0, 2), (0, 2)), Ok(()));
    // A write over a cell, then the image written whole in exactly that cell (a clear): the arena's bytes are not owed it, nothing is refused.
    let (lo, hi) = span(&s, BASE, 1, 0);
    write(&mut s, &a, lo, hi);
    s.refill_cleared(BASE, 1, 1, (0, 1));
    assert!(s.refills.refill.is_idle());
    assert_eq!(s.refill_view(&mut Io { arena: &a, rec: &mut rec, holes: &mut sink }, BASE, (0, 2), (0, 2)), Ok(()));
    // The image made again from the arena holds the write: its record is dropped, as for any surface.
    write(&mut s, &a, lo, hi);
    s.active.surfaces.get_mut(&BASE).unwrap().image = vk::Image::from_raw(9);
    assert!(!s.refill_current(BASE));
    assert_eq!(s.refill_view(&mut Io { arena: &a, rec: &mut rec, holes: &mut sink }, BASE, (0, 2), (0, 2)), Ok(()));
    assert!(rec.0.is_empty(), "{:?}", rec.0);
    done(s);
}

#[test]
fn a_surface_without_metadata_is_refilled_as_before_beside_a_compressed_one() {
    // Must change nothing: the same write over a surface without DCC or HTILE is planned and served, not refused, and the compressed
    // surface beside it is refused by name by the same write.
    let layout = layout_of(27, 56, 64, 64, 1, 1);
    let ss = layout.slice_size;
    let mut s = NativeImages::new();
    let (plain, dcc) = (BASE, BASE + 0x40000);
    assert!(ss < 0x40000);
    s.surf_insert(plain, entry(plain, layout.clone(), vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 1));
    let mut e = entry(dcc, layout, vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 1);
    e.metadata = true;
    s.surf_insert(dcc, e);
    s.refills.transfer_caps = Some(TransferCaps::default());
    let a = Arn::new(plain, 0x80000);
    write(&mut s, &a, plain + ss / 2, dcc + 8);
    assert_eq!((s.refills.refill.counts[0], s.refills.refill.counts[4]), (2, 1));
    let p = plan(&s, &a, plain, (0, 0), (0, 1), TransferCaps::default()).unwrap().expect("a plan");
    assert_eq!(p.cells.len(), 1);
    assert_eq!(plan(&s, &a, dcc, (0, 0), (0, 1), TransferCaps::default()).err(), Some(name::IMAGE_GUEST_BYTES_COMPRESSED));
    // The group that holds only the plain surface is owed the resolve exactly as it was (the refill serves it); the compressed one ends it
    // and the resolve refuses.
    assert!(s.refill_owed(&[RefillUse::Target { base: plain, level: 0, layers: (0, 1) }]));
    assert!(s.refill_owed(&[RefillUse::Target { base: dcc, level: 0, layers: (0, 1) }]));
    let (mut sink, mut rec) = (Sink, NoteRecorder::default());
    assert_eq!(s.refill_view(&mut Io { arena: &a, rec: &mut rec, holes: &mut sink }, dcc, (0, 0), (0, 1)), Err(name::IMAGE_GUEST_BYTES_COMPRESSED));
    assert!(s.refills.refill.line().contains("1 of compressed surfaces"));
    done(s);
}

/// The count of the new refusals over the saved frames (test tool, CPU only; ignored: it needs a save).
#[path = "dcc_count.rs"]
mod dcc_count;

// ---------------------------------------------------------------------------------------------
// Rule P1 (`images/refill_overwrite.rs`): cells a dispatch overwrites whole need no bytes of the arena; the compression flag lasts the surface life
// ---------------------------------------------------------------------------------------------

/// The level 1 of `rgba` / `compressed` is 256x256: the rectangle of a whole level.
const L1: CoverRect = (0, 0, 256, 256);

fn io<'a>(a: &'a Arn, rec: &'a mut NoteRecorder, sink: &'a mut Sink) -> Io<'a> {
    Io { arena: a, rec, holes: sink }
}

#[test]
fn the_layers_whose_rectangles_cover_their_whole_level_are_the_overwritten_ones() {
    use super::super::refill_overwrite::covered_layers;
    let e = (256, 128);
    // One rectangle that is the level, or more than it (a launch of whole groups rounds up), covers it; none covers nothing.
    assert_eq!(covered_layers(e, &[(0, (0, 0, 256, 128))]), vec![0]);
    assert_eq!(covered_layers(e, &[(0, (0, 0, 320, 192))]), vec![0]);
    assert_eq!(covered_layers(e, &[]), Vec::<u32>::new());
    // Part of the level: a half, a column short, a row short, a rectangle that starts inside.
    for part in [(0, 0, 128, 128), (0, 0, 255, 128), (0, 0, 256, 127), (1, 0, 256, 128), (0, 0, 0, 0)] {
        assert_eq!(covered_layers(e, &[(0, part)]), Vec::<u32>::new(), "{part:?}");
    }
    // Two halves, in either order, with an overlap, cover it; a gap does not.
    assert_eq!(covered_layers(e, &[(0, (0, 0, 128, 128)), (0, (128, 0, 256, 128))]), vec![0]);
    assert_eq!(covered_layers(e, &[(0, (128, 0, 256, 128)), (0, (0, 0, 160, 128))]), vec![0]);
    assert_eq!(covered_layers(e, &[(0, (0, 0, 100, 128)), (0, (128, 0, 256, 128))]), Vec::<u32>::new());
    // Each layer by its own rectangles: the rectangles of another layer add nothing.
    assert_eq!(covered_layers(e, &[(0, (0, 0, 256, 128)), (1, (0, 0, 128, 128)), (2, (0, 0, 128, 128)), (2, (128, 0, 256, 128))]), vec![0, 2]);
    assert_eq!(covered_layers(e, &[(0, (0, 0, 128, 128)), (1, (128, 0, 256, 128))]), Vec::<u32>::new());
}

#[test]
fn overwrite_coverage_decides_empty_disjoint_partial_and_full_at_the_real_refill() {
    let (mut store, arena) = rgba(BASE);
    let view = t_of(1, 1, 1);
    let (lo, hi) = span(&store, BASE, 1, 0);
    write(&mut store, &arena, lo, hi);
    let half = (0, 0, 128, 256);
    let right = (128, 0, 256, 256);
    for (rects, route, full) in [
        (vec![], "refill_cover_no_rectangles", false),
        (vec![(0, (0, 0, 0, 256))], "refill_cover_no_intersection", false),
        (vec![(0, (256, 0, 512, 256))], "refill_cover_no_intersection", false),
        (vec![(0, half)], "refill_cover_partial", false),
        (vec![(0, half), (1, right)], "refill_cover_partial", false),
        (vec![(0, half), (0, right)], "refill_cover_full", true),
        (vec![(0, L1)], "refill_cover_full", true),
    ] {
        let mut decisions = Vec::new();
        let mut record = |route, pass| decisions.push((route, pass));
        store.refill_overwrite_with::<true>(&view, &|| rects.clone(), &mut record);
        assert_eq!(!store.refills.refill.armed.is_empty(), full, "{rects:?}");
        assert!(decisions.contains(&(route, full)), "{rects:?}: {decisions:?}");
        assert!(decisions.contains(&("refill_arm_request", true)));
        assert_eq!(marked(&store, BASE), vec![(1, 0)], "arming never clears the mark");
    }
    let mut decisions = Vec::new();
    store.refill_overwrite_with::<true>(&view, &|| vec![(0, L1), (1, L1)], &mut |route, pass| decisions.push((route, pass)));
    assert_eq!(store.refills.refill.armed, vec![(BASE, 1, 0)]);
    assert!(decisions.contains(&("refill_arm_layer_in_view", true)));
    assert!(decisions.contains(&("refill_arm_layer_outside_view", false)));
    for (rect, full) in [(half, false), (L1, true)] {
        let mut decisions = Vec::new();
        store.refill_overwritten_with::<true>(BASE, 1, &|| vec![(0, rect)], &mut |route, pass| decisions.push((route, pass)));
        assert!(decisions.contains(&("refill_done_request", true)));
        assert!(decisions.contains(&(if full { "refill_cover_full" } else { "refill_cover_partial" }, full)));
        assert_eq!(marked(&store, BASE).is_empty(), full);
    }
    done(store);
}

#[test]
fn a_dispatch_that_stores_a_whole_level_has_the_owed_cell_of_a_compressed_surface_neither_served_nor_refused_and_then_dropped() {
    // The root-trace case: a guest write over the data of a DCC surface, then the first use is a store of the whole level.
    let (mut s, a) = compressed(false);
    let (mut sink, mut rec) = (Sink, NoteRecorder::default());
    let (lo, hi) = span(&s, BASE, 1, 0);
    write(&mut s, &a, lo, hi);
    assert_eq!(marked(&s, BASE), vec![(1, 0)]);
    // Without the proof the bind is refused by name (rule P2: bytes of a compressed surface are never texels).
    assert_eq!(s.refill_for_texture(&mut io(&a, &mut rec, &mut sink), &t_of(1, 1, 1), true, S, None), Err(name::IMAGE_GUEST_BYTES_COMPRESSED));
    // With it (armed before the bind) the bind passes, records nothing, and the mark stays until the dispatch is recorded.
    s.refill_overwrite(&t_of(1, 1, 1), &|| vec![(0, L1)]);
    assert_eq!(s.refills.refill.armed, vec![(BASE, 1, 0)]);
    assert_eq!(s.refill_for_texture(&mut io(&a, &mut rec, &mut sink), &t_of(1, 1, 1), true, S, None), Ok(()));
    assert!(rec.0.is_empty(), "{:?}", rec.0);
    assert!(s.refills.refill.armed.is_empty() && s.refills.refill.skip.is_empty(), "the arming is for that one bind");
    assert_eq!(marked(&s, BASE), vec![(1, 0)]);
    // The arming did not outlive the bind: the next bind of the cell is refused again, a reader of the same dispatch included.
    assert_eq!(s.refill_for_texture(&mut io(&a, &mut rec, &mut sink), &t_of(1, 1, 1), false, S, None), Err(name::IMAGE_GUEST_BYTES_COMPRESSED));
    // The dispatch was recorded: the cell holds the image's own bytes, nothing is owed, and a later read or draw is not refused.
    s.refill_overwritten(BASE, 1, &|| vec![(0, L1)]);
    assert!(s.refills.refill.is_idle());
    assert_eq!(s.refill_for_texture(&mut io(&a, &mut rec, &mut sink), &t_of(1, 1, 1), false, S, None), Ok(()));
    assert_eq!(s.refill_view(&mut io(&a, &mut rec, &mut sink), BASE, (0, 2), (0, 2)), Ok(()));
    assert!(!s.refill_owed(&texture_use(t_of(1, 1, 1), false)));
    assert!(rec.0.is_empty(), "{:?}", rec.0);
    done(s);
}

#[test]
fn a_dispatch_refused_between_the_bind_and_the_record_leaves_the_cell_owed() {
    let (mut s, a) = compressed(false);
    let (mut sink, mut rec) = (Sink, NoteRecorder::default());
    let (lo, hi) = span(&s, BASE, 1, 0);
    write(&mut s, &a, lo, hi);
    s.refill_overwrite(&t_of(1, 1, 1), &|| vec![(0, L1)]);
    assert_eq!(s.refill_for_texture(&mut io(&a, &mut rec, &mut sink), &t_of(1, 1, 1), true, S, None), Ok(()));
    // (The dispatch is refused after the bind: `refill_overwritten` is never called.) A later use still finds the cell owed and is refused.
    assert_eq!(marked(&s, BASE), vec![(1, 0)]);
    assert_eq!(s.refill_view(&mut io(&a, &mut rec, &mut sink), BASE, (1, 1), (0, 1)), Err(name::IMAGE_GUEST_BYTES_COMPRESSED));
    done(s);
}

#[test]
fn a_store_that_covers_only_part_of_the_cell_leaves_it_refused_and_two_halves_cover_it() {
    let (mut s, a) = compressed(false);
    let (mut sink, mut rec) = (Sink, NoteRecorder::default());
    let (lo, hi) = span(&s, BASE, 1, 0);
    write(&mut s, &a, lo, hi);
    for part in [vec![(0, (0, 0, 128, 256))], vec![(0, (0, 0, 256, 255))], vec![(1, L1)], Vec::new()] {
        s.refill_overwrite(&t_of(1, 1, 1), &|| part.clone());
        assert!(s.refills.refill.armed.is_empty(), "{part:?}");
        assert_eq!(s.refill_for_texture(&mut io(&a, &mut rec, &mut sink), &t_of(1, 1, 1), true, S, None), Err(name::IMAGE_GUEST_BYTES_COMPRESSED), "{part:?}");
        // (A dispatch recorded with a partial store drops nothing.)
        s.refill_overwritten(BASE, 1, &|| part.clone());
        assert_eq!(marked(&s, BASE), vec![(1, 0)], "{part:?}");
    }
    let halves = vec![(0, (0, 0, 128, 256)), (0, (128, 0, 256, 256))];
    s.refill_overwrite(&t_of(1, 1, 1), &|| halves.clone());
    assert_eq!(s.refill_for_texture(&mut io(&a, &mut rec, &mut sink), &t_of(1, 1, 1), true, S, None), Ok(()));
    s.refill_overwritten(BASE, 1, &|| halves.clone());
    assert!(s.refills.refill.is_idle());
    done(s);
}

#[test]
fn a_view_of_two_layers_is_served_or_refused_for_the_layer_the_stores_do_not_cover() {
    let (mut s, a) = compressed(false);
    let (mut sink, mut rec) = (Sink, NoteRecorder::default());
    // Level 1 of both layers is owed.
    for layer in 0..2 {
        let (lo, hi) = span(&s, BASE, 1, layer);
        write(&mut s, &a, lo, hi);
    }
    assert_eq!(marked(&s, BASE), vec![(1, 0), (1, 1)]);
    let two = t_of(1, 1, 2);
    // Only layer 0 is stored whole: layer 1 is still owed and refuses the view; layer 1's mark stays.
    s.refill_overwrite(&two, &|| vec![(0, L1)]);
    assert_eq!(s.refills.refill.armed, vec![(BASE, 1, 0)]);
    assert_eq!(s.refill_for_texture(&mut io(&a, &mut rec, &mut sink), &two, true, S, None), Err(name::IMAGE_GUEST_BYTES_COMPRESSED));
    s.refill_overwritten(BASE, 1, &|| vec![(0, L1)]);
    assert_eq!(marked(&s, BASE), vec![(1, 1)], "layer 0 dropped, layer 1 owed");
    // Both layers stored whole (a store with the slice axis): the view passes and both are dropped.
    let (lo, hi) = span(&s, BASE, 1, 0);
    write(&mut s, &a, lo, hi);
    let both = vec![(0, L1), (1, L1)];
    s.refill_overwrite(&two, &|| both.clone());
    assert_eq!(s.refills.refill.armed, vec![(BASE, 1, 0), (BASE, 1, 1)]);
    assert_eq!(s.refill_for_texture(&mut io(&a, &mut rec, &mut sink), &two, true, S, None), Ok(()));
    s.refill_overwritten(BASE, 1, &|| both.clone());
    assert!(s.refills.refill.is_idle());
    // A rectangle of a layer the view does not name arms nothing for the view.
    let (lo, hi) = span(&s, BASE, 1, 1);
    write(&mut s, &a, lo, hi);
    s.refill_overwrite(&t_of(1, 1, 1), &|| vec![(1, L1)]);
    assert!(s.refills.refill.armed.is_empty());
    done(s);
}

#[test]
fn a_cell_of_another_level_or_a_mark_that_covers_every_cell_is_dropped_only_for_the_level_stored() {
    let (mut s, a) = compressed(false);
    let (lo, hi) = span(&s, BASE, 1, 0);
    write(&mut s, &a, lo, hi);
    let (lo2, hi2) = span(&s, BASE, 2, 0);
    write(&mut s, &a, lo2, hi2);
    assert_eq!(marked(&s, BASE), vec![(1, 0), (2, 0)]);
    // Level 2 is 128x128: the store of level 2 drops its own cell (a rectangle past the level is clipped to it) and does not touch level 1.
    s.refill_overwritten(BASE, 2, &|| vec![(0, L1)]);
    assert_eq!(marked(&s, BASE), vec![(1, 0)], "level 2's cell is dropped, level 1's stays");
    s.refill_overwritten(BASE, 1, &|| vec![(0, (0, 0, 128, 128))]);
    assert_eq!(marked(&s, BASE), vec![(1, 0)]);
    // A write whose cells the layout does not give marks every cell: a whole level then drops that one cell only.
    let (mut t, b) = compressed(false);
    t.active.surfaces.get_mut(&BASE).unwrap().slice = None;
    write(&mut t, &b, BASE, BASE + 0x100);
    assert!(t.refills.refill.record(BASE).unwrap().all());
    t.refill_overwritten(BASE, 1, &|| vec![(0, L1)]);
    let rec = t.refills.refill.record(BASE).unwrap();
    assert!(!rec.all() && !rec.cells().contains(&(1, 0)) && rec.cells().contains(&(0, 0)) && rec.cells().contains(&(1, 1)), "{:?}", rec.cells());
    done(s);
    done(t);
}

#[test]
fn a_plain_surface_is_not_copied_for_a_cell_the_dispatch_overwrites_and_is_served_as_before_otherwise() {
    let (mut s, a) = rgba(BASE);
    s.refills.transfer_caps = Some(TransferCaps::default());
    let (lo, hi) = span(&s, BASE, 1, 0);
    write(&mut s, &a, lo, hi);
    // Must change nothing: with no proof the plan is the same cell, served from the arena.
    let p = plan(&s, &a, BASE, (1, 1), (0, 1), TransferCaps::default()).unwrap().expect("a plan");
    assert_eq!(p.cells.len(), 1);
    // With the proof the cell is not in the plan (no detile, no copy), and a cell it does not cover still is.
    s.refill_overwrite(&t_of(1, 1, 1), &|| vec![(0, L1)]);
    s.refills.refill.skip = std::mem::take(&mut s.refills.refill.armed);
    assert_eq!(plan(&s, &a, BASE, (1, 1), (0, 1), TransferCaps::default()).unwrap().is_none(), true);
    let (lo0, hi0) = span(&s, BASE, 0, 0);
    write(&mut s, &a, lo0, hi0);
    let p = plan(&s, &a, BASE, (0, 1), (0, 1), TransferCaps::default()).unwrap().expect("level 0 still owed");
    assert_eq!(p.cells.iter().map(|c| (c.level, c.layer)).collect::<Vec<_>>(), vec![(0, 0)]);
    s.refills.refill.skip.clear();
    done(s);
}

#[test]
fn what_cannot_be_overwritten_whole_asks_for_nothing_a_read_bind_takes_the_arming_and_an_idle_store_builds_no_list() {
    // A store with nothing owed never asks for the rectangles.
    let (mut s, a) = rgba(BASE);
    s.refill_overwrite(&t_of(1, 1, 1), &|| panic!("the rectangles are asked only when a cell of the view is owed"));
    s.refill_overwritten(BASE, 1, &|| panic!("nothing is owed"));
    let (lo, hi) = span(&s, BASE, 1, 0);
    write(&mut s, &a, lo, hi);
    // A view that does not hold the owed cell, or a view of a T# that does not decode, asks for nothing either.
    s.refill_overwrite(&t_of(2, 2, 1), &|| panic!("the owed cell is not in the view"));
    s.refill_overwrite(&t_of(0, 0, 1), &|| panic!("the owed cell is not in the view"));
    s.refill_overwrite(&[0; 8], &|| panic!("a T# that does not decode"));
    s.refill_overwritten(BASE + 0x1000_0000, 1, &|| panic!("another image"));
    // A read bind takes the arming and uses none of it: the cell is refused as before (a compressed surface: no device is needed to see it).
    let (mut c, ac) = compressed(false);
    let (lo, hi) = span(&c, BASE, 1, 0);
    write(&mut c, &ac, lo, hi);
    c.refill_overwrite(&t_of(1, 1, 1), &|| vec![(0, L1)]);
    assert_eq!(c.refills.refill.armed.len(), 1);
    let (mut sink, mut rec) = (Sink, NoteRecorder::default());
    assert_eq!(c.refill_for_texture(&mut io(&ac, &mut rec, &mut sink), &t_of(1, 1, 1), false, S, None), Err(name::IMAGE_GUEST_BYTES_COMPRESSED));
    assert!(c.refills.refill.armed.is_empty() && c.refills.refill.skip.is_empty());
    assert_eq!(marked(&c, BASE), vec![(1, 0)]);
    done(c);
    // A depth image and a volume are not asked about their cells (served or refused as before), and neither is a level the image does not have.
    let layout = layout_of(27, 56, 256, 256, 3, 2);
    let mut d = NativeImages::new();
    d.surf_insert(BASE, entry(BASE, layout.clone(), vk::Format::D32_SFLOAT, Made::Depth, 3, 2));
    let ad = Arn::new(BASE, 4 * layout.slice_size as usize);
    let (lo, hi) = span(&d, BASE, 1, 0);
    write(&mut d, &ad, lo, hi);
    d.refill_overwrite(&t_of(1, 1, 1), &|| panic!("a depth image"));
    d.refill_overwritten(BASE, 1, &|| panic!("a depth image"));
    assert_eq!(marked(&d, BASE), vec![(1, 0)]);
    let mut v = NativeImages::new();
    let mut e = entry(BASE, layout.clone(), vk::Format::R8G8B8A8_UNORM, Made::Texture, 3, 1);
    e.volume = true;
    v.surf_insert(BASE, e);
    // The extent a dispatch can overwrite whole: the level's of a plain 2D image (the entry is 512x512), none for a volume, a depth image, a level the
    // image does not have or an image the store does not hold.
    assert_eq!(s.refill_overwrite_extent(BASE, 0), Some((512, 512)));
    assert_eq!(s.refill_overwrite_extent(BASE, 1), Some((256, 256)));
    assert_eq!(s.refill_overwrite_extent(BASE, 2), Some((128, 128)));
    assert_eq!(s.refill_overwrite_extent(BASE, 3), None);
    assert_eq!(s.refill_overwrite_extent(BASE + 0x1000_0000, 0), None);
    assert_eq!(d.refill_overwrite_extent(BASE, 0), None);
    assert_eq!(v.refill_overwrite_extent(BASE, 0), None);
    done(s);
    done(d);
    done(v);
}

pub(in crate::gpu::native_frame) fn overwrite_request_fixtures() -> rdna::seal::WitnessBatch {
    use rdna::seal::{Evaluation, Input, Occurrence, On, Provenance, Run, WitnessBatch};
    use crate::gpu::native_frame::compute::overwrite::REQUEST;

    let (mut store, arena) = rgba(BASE);
    let view = t_of(1, 1, 1);
    let calls = std::cell::Cell::new(0);
    let rectangles = || {
        calls.set(calls.get() + 1);
        vec![(0, L1)]
    };
    let mut batch = WitnessBatch::default();
    let mut ordinal = 0;
    macro_rules! evaluation {
        ($phase:literal) => {{
            ordinal += 1;
            Evaluation::<On>::begin(&mut batch, || Input {
                row: REQUEST, scenario: "overwrite-refill", class: $phase,
                occurrence: Occurrence { command: ordinal, version: 0, generation: 0 },
                run: Run::Fixture, provenance: Provenance::Exact { facts: "recorded image age, view and mip" },
                device_offer: 0, specialization: $phase,
            })
        }};
    }
    store.refill_overwrite_evaluated::<false, _>(&view, &rectangles, &mut |_, _| {}, &mut evaluation!("arm"));
    store.refill_overwritten_evaluated::<false, _>(BASE, 1, &rectangles, &mut |_, _| {}, &mut evaluation!("done"));
    assert_eq!(calls.get(), 0);
    let (lo, hi) = span(&store, BASE, 1, 0);
    write(&mut store, &arena, lo, hi);
    for view in [[0; 8], t_of(2, 2, 1)] {
        store.refill_overwrite_evaluated::<false, _>(&view, &rectangles, &mut |_, _| {}, &mut evaluation!("arm"));
    }
    for (base, level) in [(BASE + 0x1000_0000, 1), (BASE, 3)] {
        store.refill_overwritten_evaluated::<false, _>(base, level, &rectangles, &mut |_, _| {}, &mut evaluation!("done"));
    }
    store.active.surfaces.get_mut(&BASE).unwrap().volume = true;
    store.refill_overwrite_evaluated::<false, _>(&view, &rectangles, &mut |_, _| {}, &mut evaluation!("arm"));
    store.active.surfaces.get_mut(&BASE).unwrap().volume = false;
    assert_eq!(calls.get(), 0);
    store.refill_overwrite_evaluated::<false, _>(&view, &rectangles, &mut |_, _| {}, &mut evaluation!("arm"));
    store.refill_overwritten_evaluated::<false, _>(BASE, 1, &rectangles, &mut |_, _| {}, &mut evaluation!("done"));
    assert_eq!(calls.get(), 2);
    assert!(marked(&store, BASE).is_empty());
    done(store);
    batch
}

#[test]
fn overwrite_refill_witnesses_the_guards_and_actual_mip_chain() {
    let (mut store, arena) = rgba(BASE);
    let view = t_of(1, 1, 1);
    let no_rects = || panic!("the refill guard must decide before requesting rectangles");
    let mut decisions = Vec::new();
    let mut record = |route, pass| decisions.push((route, pass));
    store.refill_overwrite_with::<true>(&view, &no_rects, &mut record);
    store.refill_overwritten_with::<true>(BASE, 1, &no_rects, &mut record);
    let (lo, hi) = span(&store, BASE, 1, 0);
    write(&mut store, &arena, lo, hi);
    store.refill_overwrite_with::<true>(&[0; 8], &no_rects, &mut record);
    store.refill_overwrite_with::<true>(&t_of(0, 1, 1), &no_rects, &mut record);
    store.refill_overwrite_with::<true>(&t_of(2, 2, 1), &no_rects, &mut record);
    store.refill_overwritten_with::<true>(BASE + 0x1000_0000, 1, &no_rects, &mut record);
    store.refill_overwritten_with::<true>(BASE, 3, &no_rects, &mut record);
    assert_eq!(store.refill_overwrite_extent_with::<true>(BASE, 2, &mut record), Some((128, 128)));
    assert_eq!(store.refill_overwrite_extent_with::<true>(BASE + 0x1000_0000, 0, &mut record), None);

    let layout = layout_of(27, 56, 256, 256, 3, 2);
    for volume in [false, true] {
        let mut other = NativeImages::new();
        let mut e = if volume {
            entry(BASE, layout.clone(), vk::Format::R8G8B8A8_UNORM, Made::Texture, 3, 1)
        } else {
            entry(BASE, layout.clone(), vk::Format::D32_SFLOAT, Made::Depth, 3, 2)
        };
        e.volume = volume;
        other.surf_insert(BASE, e);
        assert_eq!(other.refill_overwrite_extent_with::<true>(BASE, 0, &mut record), None);
        done(other);
    }
    assert_eq!(decisions, [
        ("refill_arm_idle", false),
        ("refill_done_idle", false),
        ("refill_arm_view_without_cells", false),
        ("refill_arm_view_not_owed", false),
        ("refill_arm_view_not_owed", false),
        ("refill_done_image_not_owed", false),
        ("refill_extent_mip_outside_chain", false),
        ("refill_extent_mip_in_chain", true),
        ("refill_extent_image_absent", false),
        ("refill_extent_depth_stencil", false),
        ("refill_extent_volume", false),
    ]);
    assert_eq!(marked(&store, BASE), vec![(1, 0)]);
    done(store);
}

#[test]
fn a_compression_flag_set_by_a_use_lasts_and_marks_a_surface_whose_start_was_proven_or_saved() {
    // A surface with no frame-start hole (`metadata` false: its start was proven or saved) whose T# or target says compression is on.
    let (mut s, a) = rgba(BASE);
    s.refills.transfer_caps = Some(TransferCaps::default());
    // Must change nothing: with no use that says so, the surface is plain and the write is planned and counted as before.
    let (lo, hi) = span(&s, BASE, 1, 0);
    write(&mut s, &a, lo, hi);
    assert_eq!((s.refills.refill.counts[0], s.refills.refill.counts[4]), (1, 0));
    assert!(plan(&s, &a, BASE, (1, 1), (0, 1), TransferCaps::default()).unwrap().is_some());
    // A use that says compression is off does not set it, a use of another surface does not either.
    s.note_compression(BASE, false);
    s.note_compression(BASE + 0x1000_0000, true);
    assert!(!s.active.surfaces[&BASE].dcc);
    assert!(plan(&s, &a, BASE, (1, 1), (0, 1), TransferCaps::default()).unwrap().is_some());
    // A use that says it is on: the cells already owed are refused by the compressed name, and the next write counts as a compressed one.
    s.note_compression(BASE, true);
    assert!(s.active.surfaces[&BASE].dcc && !s.active.surfaces[&BASE].metadata);
    assert_eq!(plan(&s, &a, BASE, (1, 1), (0, 1), TransferCaps::default()).err(), Some(name::IMAGE_GUEST_BYTES_COMPRESSED));
    let (lo0, hi0) = span(&s, BASE, 0, 1);
    write(&mut s, &a, lo0, hi0);
    assert_eq!((s.refills.refill.counts[0], s.refills.refill.counts[4]), (2, 1));
    // A later use that says it is off does not clear the flag (it lasts the surface's life).
    s.note_compression(BASE, false);
    assert!(s.active.surfaces[&BASE].dcc);
    assert_eq!(plan(&s, &a, BASE, (0, 0), (1, 1), TransferCaps::default()).err(), Some(name::IMAGE_GUEST_BYTES_COMPRESSED));
    // The same surface through a depth target with HTILE (`Made::Depth`) and through `grow`'s kept entry is the same flag: it is a field of the entry.
    // P1 serves such a surface as it serves one with a frame-start hole: the cell the dispatch overwrites is neither refused nor copied.
    let (mut sink, mut rec) = (Sink, NoteRecorder::default());
    s.refill_overwrite(&t_of(1, 1, 1), &|| vec![(0, L1)]);
    assert_eq!(s.refill_for_texture(&mut io(&a, &mut rec, &mut sink), &t_of(1, 1, 1), true, S, None), Ok(()));
    s.refill_overwritten(BASE, 1, &|| vec![(0, L1)]);
    assert_eq!(marked(&s, BASE), vec![(0, 1)]);
    assert_eq!(s.refill_view(&mut io(&a, &mut rec, &mut sink), BASE, (0, 0), (1, 1)), Err(name::IMAGE_GUEST_BYTES_COMPRESSED));
    assert!(rec.0.is_empty(), "{:?}", rec.0);
    done(s);
}

/// A multi-fail refill: the surface is compressed (DCC) and its colour format's texel size differs from the layout's, and its cells are
/// owed over a layer the image wrote last. Production stops at its first refusal (compression), the only failing rule; the run-all report
/// still names every later failing rule as a research line (never a failing rule), and every rule past the stop that needs inputs the
/// plan never read is named not evaluated.
#[test]
fn fixm3b4b_refill_reasons_keep_every_failing_rule() {
    use crate::gpu::native_frame::issue::allwhy::Evidence;
    let (mut s, arena) = rgba(BASE);
    s.refills.transfer_caps = Some(TransferCaps::default());
    let (lo, hi) = span(&s, BASE, 1, 0);
    let e = s.active.surfaces.get_mut(&BASE).unwrap();
    e.dcc = true;
    e.format = vk::Format::R8_UNORM;
    s.contents.ledger.record_levels(BASE, 0, 1, (0, 1));
    ImageStore::memory_written(&mut s, range(lo, hi));
    let mut evidence = Evidence::default();
    s.observe_refill_view(&arena, BASE, (1, 1), (0, 1), false, &mut evidence);
    let lines = evidence.reason_lines();
    // The report before the stop became native (captured from the keep-going plan at a2da8cfc) named the same two rules: the stop is
    // the one failing rule, the other is a research line. Its guest sync detail came from a layer sync production never reaches after
    // the compression stop; that sync is now named not evaluated.
    let failing: Vec<&str> = lines.iter().filter_map(|l| l.strip_prefix("failure ")).map(|l| l.split(' ').next().unwrap()).collect();
    assert_eq!(failing, ["image_guest_bytes_compressed"], "{lines:#?}");
    assert!(!evidence.contains(name::IMAGE_GUEST_FORMAT));
    assert_eq!(lines, [
        "failure image_guest_bytes_compressed {}".to_string(),
        "unevaluated refill:cell_route: not evaluated: after native stop at refill:guest_compression".to_string(),
        "unevaluated refill:device_detile: not evaluated: after native stop at refill:guest_compression".to_string(),
        "unevaluated refill:layer_sync: not evaluated: after native stop at refill:guest_compression".to_string(),
        "research image_guest_format_unserved: after native stop at refill:guest_compression".to_string(),
    ]);
    // The plan itself (live and strict) stops at the same first refusal, and the observation changed nothing.
    assert_eq!(plan(&s, &arena, BASE, (1, 1), (0, 1), TransferCaps::default()).unwrap_err(), name::IMAGE_GUEST_BYTES_COMPRESSED);
    done(s);
}

/// Must change nothing: a view the plan serves whole (no refusal) gives the same pending work as before and no research or
/// not-evaluated line.
#[test]
fn fixm3b4b_refill_without_a_stop_has_no_research() {
    use crate::gpu::native_frame::issue::allwhy::{Evidence, ImageCheck, ImageWork};
    let (mut s, arena) = rgba(BASE);
    s.refills.transfer_caps = Some(TransferCaps::default());
    let (lo, hi) = span(&s, BASE, 1, 0);
    ImageStore::memory_written(&mut s, range(lo, hi));
    let mut evidence = Evidence::default();
    s.observe_refill_view(&arena, BASE, (1, 1), (0, 1), false, &mut evidence);
    assert!(evidence.reason_lines().is_empty(), "{:#?}", evidence.reason_lines());
    let p = plan(&s, &arena, BASE, (1, 1), (0, 1), TransferCaps::default()).unwrap().unwrap();
    for cell in &p.cells {
        let work = ImageWork::Refill(BASE, cell.level, cell.layer);
        for check in [ImageCheck::RefillSource, ImageCheck::RefillStaging, ImageCheck::RefillUpload] {
            evidence.image_completed(work, check);
        }
    }
    done(s);
}
