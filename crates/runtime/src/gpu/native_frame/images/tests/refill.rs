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

struct Sink;
impl HoleSink for Sink {
    fn hole(&mut self, _h: Hole) {}
}

/// An arena of one run of guest memory whose buffer writes carry stamps (as the real arena's).
struct Arn {
    w: Arc<Written>,
    run: OneRun,
}

impl Arn {
    fn new(base: u64, len: usize) -> Arn {
        Arn { w: Arc::new(Written::default()), run: OneRun { base, bytes: vec![0; len], save_holes: Vec::new() } }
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

fn layout_of(sw_mode: u32, format: u16, width: u32, height: u32, levels: u32, slices: u32) -> NativeLayout {
    NativeLayout::new_evidence(&SurfaceDesc { sw_mode, format, width, height, levels, slices, linear_pitch: (sw_mode == 0).then(|| width.next_multiple_of(64)) }, GAME_PIPES).expect("layout")
}

/// A surface the store holds at `base`, with no device image (the handles are null).
fn entry(base: u64, layout: NativeLayout, format: vk::Format, made: Made, levels: u32, layers: u32) -> Entry {
    let ss = layout.slice_size;
    let depth = old::is_depth(format);
    Entry {
        cube_ok: false,
        sparse: None,
        dense: None,
        device_value: Vec::new(),
        image: vk::Image::null(),
        memory: vk::DeviceMemory::null(),
        format,
        width: 512,
        height: 512,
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
        stencil_tiled: false,
        stencil_sw_mode: 0,
        samples: 1,
        msaa_storage: false,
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
fn span(s: &NativeImages, base: u64, level: u32, layer: u32) -> (u64, u64) {
    match s.surfaces[&base].reach(Some((level, level, (layer, 1)))) {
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
    s.refill.record(base).map(|r| r.cells().iter().copied().collect()).unwrap_or_default()
}

/// Without any device (the surfaces are made of null handles), a store drops without freeing.
fn done(mut s: NativeImages) {
    s.surfaces.clear();
}

#[test]
fn a_buffer_write_over_one_texture_level_marks_and_refills_only_that_cell() {
    let (mut s, a) = rgba(BASE);
    let (lo, hi) = span(&s, BASE, 1, 0);
    write(&mut s, &a, lo, hi);
    assert_eq!(marked(&s, BASE), vec![(1, 0)]);
    assert!(!s.refill.record(BASE).unwrap().all());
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
    s.ledger.record_levels(BASE, 0, 2, (0, 2));
    let (lo, hi) = span(&s, BASE, 1, 0);
    write(&mut s, &a, lo, lo + (hi - lo) / 2);
    let p = plan(&s, &a, BASE, (0, 2), (0, 2), TransferCaps::default()).unwrap().unwrap();
    assert_eq!(p.cells.iter().map(|c| (c.level, c.layer)).collect::<Vec<_>>(), vec![(1, 0)]);
    assert_eq!(p.sync, vec![range(BASE, BASE + s.surfaces[&BASE].slice.unwrap())], "the layer's own bytes go to the arena before the whole cell is refilled");
    // The same write before the image's own write: the image's bytes are the newer ones, so the sync puts them in the arena and the refill
    // that follows moves them back unchanged: exact, and the layer is synced as well.
    let (mut t, b) = rgba(BASE);
    write(&mut t, &b, lo, lo + (hi - lo) / 2);
    t.ledger.record_levels(BASE, 0, 2, (0, 2));
    let q = plan(&t, &b, BASE, (0, 2), (0, 2), TransferCaps::default()).unwrap().unwrap();
    assert_eq!(q.sync.len(), 1, "an older buffer write is no reason to leave the image's bytes out of the sync");
    done(s);
    done(t);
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
    let e = &s.surfaces[&BASE];
    assert!(!e.created_holes && e.pending.is_empty() && !e.any_created_holes(), "the fill does not make the image unproven");
    assert!(s.fill_lines.iter().any(|l| l.contains("refilled from the arena")), "{:?}", s.fill_lines);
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
    assert!(!s.surfaces[&BASE].created_holes);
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
    assert!(s.refill.record(BASE).is_none() && s.refill.is_idle());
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
    let end = s.surfaces[&BASE].range.map(|(b, l)| b + l).unwrap();
    // Before the surface, after it, and a zero-length write: nothing is marked and nothing is owed.
    write(&mut s, &a, BASE - 0x2000, BASE);
    write(&mut s, &a, end, end + 0x4000);
    ImageStore::memory_written(&mut s, GuestRange { base: BASE + 0x100, len: 0 });
    assert!(s.refill.is_idle() && s.refill.counts == [0; 4]);
    assert!(plan(&s, &a, BASE, (0, 2), (0, 2), TransferCaps::default()).unwrap().is_none());
    // A write over one cell: a read of another cell owes nothing, and the store's other surface (a second image) is not touched.
    let (lo, hi) = span(&s, BASE, 0, 0);
    write(&mut s, &a, lo, hi);
    assert_eq!(marked(&s, BASE), vec![(0, 0)]);
    assert!(plan(&s, &a, BASE, (1, 2), (0, 2), TransferCaps::default()).unwrap().is_none());
    // A new frame resets the counts and keeps the marks: the arena still holds the write (`a_mark_of_frame_n_is_owed_in_frame_n_plus_2`).
    s.refill.new_frame();
    s.refill_prune();
    assert!(!s.refill.is_idle() && s.refill.counts == [0; 4]);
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
fn a_write_across_two_surfaces_marks_each_by_its_own_cells_and_a_dcc_surface_is_left_alone() {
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
    assert!(s.refill.record(b3).is_none(), "its data bytes are the compressor's, not its texels (mem-0051, mem-0052)");
    assert_eq!(s.refill.counts[0], 2);
    done(s);
}

#[test]
fn an_image_made_again_holds_the_arenas_bytes_and_a_grown_one_keeps_what_it_is_owed() {
    let (mut s, a) = rgba(BASE);
    let (lo, hi) = span(&s, BASE, 1, 0);
    write(&mut s, &a, lo, hi);
    // The image was retired and made again from the arena: its bytes are the arena's.
    s.surfaces.get_mut(&BASE).unwrap().image = vk::Image::from_raw(9);
    assert!(!s.refill_current(BASE));
    assert!(s.refill.is_idle());
    // Marked again, then grown (a new image carrying the old layers): the cells stay owed.
    s.surfaces.get_mut(&BASE).unwrap().image = vk::Image::from_raw(10);
    write(&mut s, &a, lo, hi);
    s.grown += 1;
    s.surfaces.get_mut(&BASE).unwrap().image = vk::Image::from_raw(11);
    assert!(s.refill_current(BASE));
    assert_eq!(marked(&s, BASE), vec![(1, 0)]);
    done(s);
}

#[test]
fn what_the_layout_does_not_give_is_refused_by_name_not_dropped() {
    // No layer stride: the cells of a write are not known, the whole image is marked, and a use of it names the reason.
    let (mut s, a) = rgba(BASE);
    s.surfaces.get_mut(&BASE).unwrap().slice = None;
    write(&mut s, &a, BASE, BASE + 0x100);
    assert!(s.refill.record(BASE).unwrap().all());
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
    u.surfaces.get_mut(&BASE).unwrap().format = vk::Format::R8_UNORM;
    write(&mut u, &c, lo, hi);
    assert_eq!(plan(&u, &c, BASE, (0, 2), (0, 2), TransferCaps::default()).err(), Some(name::IMAGE_GUEST_FORMAT));
    // An image whose data is DCC or HTILE is never marked, so no use names it; one that became so after is named.
    let (mut v, d) = rgba(BASE);
    write(&mut v, &d, lo, hi);
    v.surfaces.get_mut(&BASE).unwrap().metadata = true;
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
        assert_eq!(u64::from(old::texel_bytes(vkf)), 1u64 << layout.elem_log2, "{name}: the test's format is the layout's element");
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
        assert!(s.refill.is_idle(), "{name}: the cell is served once");
        assert_eq!(s.refill.counts[1], 1);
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
        s.surfaces.clear();
        unsafe {
            c.wait_idle();
            c.device.destroy_image(image, None);
            c.device.free_memory(memory, None);
        }
    }
    assert!(compared > 100_000, "compared {compared}");
}

/// One frame's start as the store does it for the marks.
fn next_frame(s: &mut NativeImages) {
    s.refill.new_frame();
    s.refill_prune();
}

#[test]
fn a_mark_of_frame_n_is_owed_in_frame_n_plus_2() {
    let (mut s, a) = rgba(BASE);
    let (lo, hi) = span(&s, BASE, 1, 0);
    write(&mut s, &a, lo, hi);
    assert_eq!(s.refill.counts[0], 1);
    // Two frames pass with no read of the cell: the mark and the count of the frame it was made in behave as before.
    next_frame(&mut s);
    next_frame(&mut s);
    assert_eq!(s.refill.counts, [0; 4], "the counts are the frame's own");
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
    s.surfaces.get_mut(&BASE).unwrap().image = vk::Image::from_raw(5);
    write(&mut s, &a, lo, hi);
    s.surfaces.get_mut(&BASE).unwrap().image = vk::Image::from_raw(6);
    next_frame(&mut s);
    assert!(s.refill.is_idle(), "a replaced image holds the arena's bytes");
    // Destroyed: the image left the store (retired) with cells owed it.
    s.surfaces.get_mut(&BASE).unwrap().image = vk::Image::from_raw(7);
    write(&mut s, &a, lo, hi);
    let gone = s.surf_remove(&BASE).unwrap();
    next_frame(&mut s);
    assert!(s.refill.is_idle(), "an image no longer held owes nothing");
    s.surf_insert(BASE, gone);
    // Grown: the new image carries the old layers, the debt follows it (and stays through the frames after).
    write(&mut s, &a, lo, hi);
    s.grown += 1;
    s.surfaces.get_mut(&BASE).unwrap().image = vk::Image::from_raw(8);
    next_frame(&mut s);
    next_frame(&mut s);
    assert_eq!(marked(&s, BASE), vec![(1, 0)]);
    // Parked (another shape took the base for a while): the debt waits for its image.
    let parked = s.surf_remove(&BASE).unwrap();
    s.parked.entry(BASE).or_default().push(Parked { e: parked, rows: Rows::default(), shadowed: false });
    next_frame(&mut s);
    assert_eq!(marked(&s, BASE), vec![(1, 0)]);
    // Unrelated growth elsewhere between two frames does not turn a later replacement into a growth.
    let back = s.parked.get_mut(&BASE).unwrap().pop().unwrap().e;
    s.surf_insert(BASE, back);
    next_frame(&mut s);
    s.grown += 1;
    s.surfaces.get_mut(&BASE).unwrap().image = vk::Image::from_raw(9);
    next_frame(&mut s);
    assert_eq!(marked(&s, BASE), vec![(1, 0)], "growth was counted: the old layers were carried");
    s.surfaces.get_mut(&BASE).unwrap().image = vk::Image::from_raw(10);
    next_frame(&mut s);
    assert!(s.refill.is_idle(), "no growth since the last frame: it was made again from the arena");
    s.parked.clear();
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
    assert!(!s.refill_owed(&[RefillUse::Target { base: BASE, layers: (0, 2) }]));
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
    assert!(!s.refill_owed(&[RefillUse::Target { base: BASE, layers: (0, 2) }]));
    let (lo0, hi0) = span(&s, BASE, 0, 1);
    write(&mut s, &a, lo0, hi0);
    assert!(s.refill_owed(&[RefillUse::Target { base: BASE, layers: (1, 1) }]));
    assert!(s.refill_owed(&[RefillUse::Target { base: BASE, layers: (0, 2) }]));
    assert!(!s.refill_owed(&[RefillUse::Target { base: BASE, layers: (0, 1) }]), "layer 0 level 0 is not marked");
    // Another image's use owes nothing, and a use whose T# does not decode is left to the resolver.
    assert!(!s.refill_owed(&[RefillUse::Target { base: BASE + 0x1000_0000, layers: (0, 2) }]));
    assert!(!s.refill_owed(&texture_use([0; 8], false)));
    // A mark whose image was replaced owes nothing to the image held.
    s.surfaces.get_mut(&BASE).unwrap().image = vk::Image::from_raw(4);
    assert!(!s.refill_owed(&[RefillUse::Target { base: BASE, layers: (0, 2) }]));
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
    s.refill_for_texture(&mut Io { arena: &a, rec: &mut rec, holes: &mut sink }, &words, true, ImageUses::default()).unwrap();
    let got = s.refill_watch_end();
    assert_eq!(got, vec![RefillUse::Target { base: BASE, layers: (0, 2) }, RefillUse::Texture { tsharp: words, write: true, uses: ImageUses::default() }]);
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
