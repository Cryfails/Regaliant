//! `images/alias/creation.rs` (ALIAS-14): an image made after a held writer ran is owed the writer's bytes, not made unproven, where every
//! check of the write-time handoff passes and the homes table says a cell of the writer's image holds them. Plan and records only (no device);
//! the write-back and the refill are the existing `sync_to_arena_of` and `refill_run`.

use super::*;
use super::refill::{entry, layout_of};
use crate::gpu::native_frame::images::alias::Marks;

const A: u64 = 0x40_0000;

fn range(a: u64, b: u64) -> GuestRange {
    GuestRange { base: a, len: b - a }
}

fn done(mut s: NativeImages) {
    s.active.surfaces.clear();
}

fn rgba(w: u32) -> NativeLayout {
    layout_of(27, 56, w, w, 1, 1)
}

/// The writer W (three layers of RGBA8 at `A`) wrote all its layers, then nothing else: no image shares its bytes yet. Returns the store, W,
/// where the partner P lies (one slice after W, so W's layers 1 and 2 are P's layers 0 and 1) and the slice size.
fn writer_first(caps: TransferCaps) -> (NativeImages, u64, u64, u64) {
    let ss = rgba(128).slice_size;
    let (w, p) = (A, A + ss);
    let mut s = NativeImages::new();
    s.refills.transfer_caps = Some(caps);
    s.surf_insert(w, entry(w, rgba(128), vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 3));
    s.link_overlaps(w);
    s.mark_written_levels(w, 0, 0, (0, 3));
    (s, w, p, ss)
}

/// The image P (eight layers of RGBA8) is made over the writer's bytes. Returns what `marks_at_creation` found and what is marked after the
/// creation handoff.
fn make(s: &mut NativeImages, p: u64) -> (Option<Marks>, Marks) {
    s.surf_insert(p, entry(p, rgba(128), vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 8));
    s.link_overlaps(p);
    let found = s.marks_at_creation(p);
    let marks = match s.marks_at_creation(p) {
        Some(m) => s.creation_handoff(p, m),
        None => return (found, Marks::Cells(BTreeSet::new())),
    };
    let after = match &marks {
        Marks::Whole => Marks::Whole,
        Marks::Cells(c) => Marks::Cells(c.clone()),
    };
    s.apply_marks(p, marks);
    (found, after)
}

fn cells(c: &[(u32, u32)]) -> Marks {
    Marks::Cells(c.iter().copied().collect())
}

fn marked(s: &NativeImages, base: u64) -> Vec<(u32, u32)> {
    s.refills.refill.record(base).map(|r| r.cells().iter().copied().collect()).unwrap_or_default()
}

/// What a read of the layer names (the ledger's own test of a cell: a created image has no recorded row, the save proves it unless a hole
/// or an alias mark says otherwise).
fn unproven(s: &NativeImages, base: u64, layer: u32) -> Option<(&'static str, u32)> {
    let e = &s.active.surfaces[&base];
    s.contents.ledger.unproven(base, 0, 0, (layer, 1), e.holes(), e.incomplete)
}

/// Today's mark: nothing owed, the cells the writer's rows reached are unproven.
fn kept_as_today(s: &NativeImages, p: u64, found: &Option<Marks>, after: &Marks, what: &str) {
    assert_eq!(found.as_ref(), Some(&cells(&[(0, 0), (0, 1)])), "{what}");
    assert_eq!(after, &cells(&[(0, 0), (0, 1)]), "{what}: the marks are untouched");
    assert!(marked(s, p).is_empty(), "{what}");
    assert_eq!(unproven(s, p, 0), Some((hole::IMAGE_CONTENTS_UNPROVEN, 0)), "{what}");
    assert_eq!(unproven(s, p, 1), Some((hole::IMAGE_CONTENTS_UNPROVEN, 0)), "{what}");
}

#[test]
fn a_cell_home_of_a_proven_writer_is_owed_not_marked() {
    let (mut s, w, p, ss) = writer_first(TransferCaps::default());
    let (found, after) = make(&mut s, p);
    // Today the image is unproven over the writer's layers 1 and 2; now those cells are owed the writer's bytes.
    assert_eq!(found, Some(cells(&[(0, 0), (0, 1)])));
    assert_eq!(after, cells(&[]));
    assert_eq!(marked(&s, p), vec![(0, 0), (0, 1)]);
    assert_eq!(s.refills.refill.record(p).unwrap().alias(), &[(p, p + 2 * ss, w)]);
    assert_eq!(s.refills.refill.alias_counts, [2, 0, 0]);
    let e = &s.active.surfaces[&p];
    assert!(e.alias_holes.is_empty() && !e.created_holes && e.pending.is_empty());
    for y in 0..8 {
        assert_eq!(unproven(&s, p, y), None, "layer {y}");
    }
    assert_eq!(s.refills.refill.alias_compressed_plain, 0);
    done(s);
}

#[test]
fn a_surface_home_of_proven_writer_cells_is_owed() {
    // A write that named no level put one piece over the writer's whole range (`Home::Surface`); the writer's cells under it were recorded.
    let (mut s, w, p, ss) = writer_first(TransferCaps::default());
    s.contents.ledger.homes.put(w, w + 3 * ss, Home::Surface { base: w }, 99);
    let (found, after) = make(&mut s, p);
    assert_eq!(found, Some(cells(&[(0, 0), (0, 1)])));
    assert_eq!(after, cells(&[]));
    assert_eq!(marked(&s, p), vec![(0, 0), (0, 1)]);
    assert_eq!(s.refills.refill.record(p).unwrap().alias(), &[(p, p + 2 * ss, w)]);
    done(s);
    // The piece lies outside the writer's plane bytes (its range is one layer, the rest is not a texel of it): today's mark.
    let (mut s, w, p, ss) = writer_first(TransferCaps::default());
    s.contents.ledger.homes.put(w, w + 3 * ss, Home::Surface { base: w }, 99);
    s.surf_insert(p, entry(p, rgba(128), vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 8));
    s.link_overlaps(p);
    s.active.surfaces.get_mut(&w).unwrap().range = Some((w, ss));
    let found = s.marks_at_creation(p);
    let marks = s.creation_handoff(p, Marks::Cells([(0, 0), (0, 1)].into_iter().collect()));
    assert_eq!(found, Some(cells(&[(0, 0), (0, 1)])));
    assert_eq!(marks, cells(&[(0, 0), (0, 1)]), "a surface piece past the writer's plane bytes keeps both marks");
    assert!(marked(&s, p).is_empty());
    done(s);
}

#[test]
fn a_refused_writer_an_unknown_or_arena_home_and_a_hole_keep_todays_mark() {
    // A write that did not run (refused): the cells are unproven by the writer's own refusal, nothing is owed.
    let ss = rgba(128).slice_size;
    let (mut s, w, p, _) = writer_first(TransferCaps::default());
    s.refused_write_levels(w, 0, 0, (0, 3));
    let (found, after) = make(&mut s, p);
    kept_as_today(&s, p, &found, &after, "a refused writer");
    done(s);
    // Bytes a skipped command would have written over the writer's: the table holds them as unknown.
    let (mut s, _, p, _) = writer_first(TransferCaps::default());
    s.homes_skipped_wrote(range(p, p + ss));
    let (found, after) = make(&mut s, p);
    assert_eq!(found, Some(cells(&[(0, 0), (0, 1)])));
    assert_eq!(after, cells(&[(0, 0)]), "the unknown bytes lie over the partner's layer 0; layer 1 is still the writer's");
    assert_eq!(marked(&s, p), vec![(0, 1)]);
    assert_eq!(unproven(&s, p, 0).map(|u| u.0), Some(hole::IMAGE_CONTENTS_UNPROVEN));
    done(s);
    // A buffer write after the writer: the arena is the newest home of that layer, which keeps its mark; the other layer is still owed.
    let (mut s, w, p, ss) = writer_first(TransferCaps::default());
    s.homes_memory_written(range(p, p + ss));
    let (found, after) = make(&mut s, p);
    assert_eq!(found, Some(cells(&[(0, 0), (0, 1)])));
    assert_eq!(after, cells(&[(0, 0)]));
    assert_eq!(marked(&s, p), vec![(0, 1)]);
    assert_eq!(s.refills.refill.record(p).unwrap().alias(), &[(p + ss, p + 2 * ss, w)]);
    assert_eq!(unproven(&s, p, 0).map(|u| u.0), Some(hole::IMAGE_CONTENTS_UNPROVEN));
    assert_eq!(unproven(&s, p, 1), None);
    done(s);
    // The writer wrote only part of its cells (no cover of a whole cell) and a hole is named over them: nothing proves the cell holds the memory's
    // newest bytes, so today's mark stays (a whole write would prove it: a recorded cell is proven by the command that wrote it).
    let ss = rgba(128).slice_size;
    let (w, p) = (A, A + ss);
    let mut s = NativeImages::new();
    s.refills.transfer_caps = Some(TransferCaps::default());
    s.surf_insert(w, entry(w, rgba(128), vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 3));
    s.link_overlaps(w);
    s.active.surfaces.get_mut(&w).unwrap().created_holes = true;
    s.mark_written_cover(w, 0, 0, (0, 3), Must::Nothing);
    let (found, after) = make(&mut s, p);
    kept_as_today(&s, p, &found, &after, "a writer cell with a hole");
    done(s);
    // The writer's cell is itself owed another surface's bytes: the writer's image does not hold the memory's newest bytes.
    let (mut s, w, p, ss) = writer_first(TransferCaps::default());
    ImageStore::memory_written(&mut s, range(w + ss, w + 2 * ss));
    assert!(s.refill_view_owed(w, (0, 0), (1, 1)));
    let (found, after) = make(&mut s, p);
    assert_eq!(found, Some(cells(&[(0, 0), (0, 1)])));
    assert_eq!(after, cells(&[(0, 0)]), "layer 0 of the partner is the writer's owed layer 1: kept; layer 1 is the writer's layer 2: owed");
    assert_eq!(marked(&s, p), vec![(0, 1)]);
    done(s);
}

#[test]
fn an_earlier_frame_or_earlier_shape_writer_keeps_the_whole_mark() {
    let (mut s, w, p, _) = writer_first(TransferCaps::default());
    s.active.surfaces.get_mut(&w).unwrap().native_made = true;
    let (found, after) = make(&mut s, p);
    assert_eq!(found, Some(Marks::Whole));
    assert_eq!(after, Marks::Whole);
    assert!(marked(&s, p).is_empty());
    assert!(s.active.surfaces[&p].created_holes);
    done(s);
    let (mut s, w, p, _) = writer_first(TransferCaps::default());
    s.active.surfaces.get_mut(&w).unwrap().prior_shape_wrote = true;
    let (_, after) = make(&mut s, p);
    assert_eq!(after, Marks::Whole);
    assert!(marked(&s, p).is_empty());
    done(s);
}

#[test]
fn a_compressed_image_is_owed_the_plain_cells_and_counted() {
    for (what, edit) in [
        ("dcc", (|e: &mut Entry| e.dcc = true) as fn(&mut Entry)),
        ("metadata", |e: &mut Entry| e.metadata = true),
        ("both", |e: &mut Entry| { e.dcc = true; e.metadata = true; }),
    ] {
        let (mut s, w, p, ss) = writer_first(TransferCaps::default());
        s.surf_insert(p, entry(p, rgba(128), vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 8));
        edit(s.active.surfaces.get_mut(&p).unwrap());
        s.link_overlaps(p);
        let marks = s.marks_at_creation(p).unwrap();
        let marks = s.creation_handoff(p, marks);
        assert_eq!(marks, cells(&[]), "{what}");
        assert_eq!(marked(&s, p), vec![(0, 0), (0, 1)], "{what}");
        assert_eq!(s.refills.refill.record(p).unwrap().alias_only().len(), 2, "{what}: owed by the alias debt alone");
        assert_eq!(s.refills.refill.record(p).unwrap().alias(), &[(p, p + 2 * ss, w)], "{what}");
        assert_eq!(s.refills.refill.alias_compressed_plain, 2, "{what}");
        assert!(s.refills.refill.line().contains("alias_compressed_partner_as_plain: 2"), "{what}");
        done(s);
    }
}

#[test]
fn a_depth_image_follows_the_device_report() {
    // A colour writer of 32-bit float texels under a 32-bit float depth image made after it: without VK_EXT_depth_range_unrestricted the
    // texels outside [0, 1] are poison in a depth image, so today's mark stays; with it the cells are owed.
    let layout = layout_of(27, 56, 128, 128, 1, 1);
    let ss = layout.slice_size;
    for (reported, owed) in [(true, true), (false, false)] {
        let (w, p) = (A, A + ss);
        let mut s = NativeImages::new();
        s.refills.transfer_caps = Some(TransferCaps::of_device(reported));
        s.surf_insert(w, entry(w, layout.clone(), vk::Format::R32_SFLOAT, Made::Color, 1, 2));
        s.link_overlaps(w);
        s.mark_written_levels(w, 0, 0, (0, 2));
        s.surf_insert(p, entry(p, layout.clone(), vk::Format::D32_SFLOAT, Made::Depth, 1, 2));
        s.link_overlaps(p);
        let marks = s.marks_at_creation(p).unwrap();
        let marks = s.creation_handoff(p, marks);
        assert_eq!(marks, if owed { cells(&[]) } else { cells(&[(0, 0)]) }, "reported {reported}");
        assert_eq!(marked(&s, p), if owed { vec![(0, 0)] } else { vec![] }, "reported {reported}");
        done(s);
    }
}

#[test]
fn partner_layout_refused_is_counted_and_a_created_image_without_a_writer_changes_nothing() {
    // No writer wrote: nothing is taken, nothing owed, no count.
    let ss = rgba(128).slice_size;
    let (w, p) = (A, A + ss);
    let mut s = NativeImages::new();
    s.refills.transfer_caps = Some(TransferCaps::default());
    s.surf_insert(w, entry(w, rgba(128), vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 3));
    s.link_overlaps(w);
    s.surf_insert(p, entry(p, rgba(128), vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 8));
    s.link_overlaps(p);
    assert_eq!(s.marks_at_creation(p), None);
    assert!(s.refills.refill.is_idle());
    assert_eq!(s.refills.refill.alias_counts, [0; 3]);
    assert_eq!((s.refills.refill.alias_compressed_plain, s.refills.refill.alias_layout_refused), (0, 0));
    done(s);
}

/// Needs a device: `lane_test.sh fixm6alias3l alias_handoff_gpu_cost_on_the_device --include-ignored`. The GPU cost of one handoff served: the writer W (two layers) wrote
/// its layers, so the partner P (two layers, one slice after W's start) is owed W's layer 1 as its cell (0, 0). `refill_view` of that cell writes W's layer back to
/// the arena (`sync_to_arena_of`: `vkCmdCopyImageToBuffer` and the tile kernel), then refills P's cell from the arena (detile kernel and `vkCmdCopyBufferToImage`).
/// The time is between two `vkCmdWriteTimestamp`s around the recorded work, `timestampPeriod` of the device printed with its name. Texels are 8 bytes (guest format 64,
/// R32G32_UINT, 1920 x 1080, swizzle mode 27): the same bytes a texel of RGBA16F has.
#[test]
#[ignore]
fn alias_handoff_gpu_cost_on_the_device() {
    use crate::gpu::native_frame::issue::arena::Written;
    use crate::gpu::native_frame::issue::barrier::VkRecorder;
    use crate::gpu::native_frame::issue::seam::{Hole, HoleSink};
    use std::sync::Arc;
    struct Sink;
    impl HoleSink for Sink {
        fn hole(&mut self, _h: Hole) {}
    }
    struct Dev {
        buf: vk::Buffer,
        w: Arc<Written>,
        total: u64,
    }
    impl Arena for Dev {
        fn locate(&self, r: GuestRange) -> Result<BufRef, &'static str> {
            (r.base >= A && r.base + r.len <= A + self.total).then(|| BufRef { buffer: self.buf, offset: r.base - A, len: r.len }).ok_or("arena_gap")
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
    crate::gpu::vk::init().unwrap();
    let c = ctx();
    assert!(crate::gpu::native_frame::gpudetile::available() && crate::gpu::native_frame::gpudetile::tile_available());
    let layout = layout_of(27, 64, 1920, 1080, 1, 2);
    let ss = layout.slice_size;
    let (w, p) = (A, A + ss);
    let total = 3 * ss;
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC;
    let (abuf, _, _) = c.host_buffer(total + 64, usage).unwrap();
    let make_image = || {
        let ci = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R32G32_UINT)
            .extent(vk::Extent3D { width: 1920, height: 1080, depth: 1 })
            .mip_levels(1)
            .array_layers(2)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let image = unsafe { c.device.create_image(&ci, None) }.unwrap();
        let memory = c.alloc(unsafe { c.device.get_image_memory_requirements(image) }, vk::MemoryPropertyFlags::DEVICE_LOCAL).unwrap();
        unsafe { c.device.bind_image_memory(image, memory, 0) }.unwrap();
        (image, memory)
    };
    let (wi, wm) = make_image();
    let (pi, pm) = make_image();
    let written = Arc::new(Written::default());
    let mut rec = VkRecorder::new(vec![(abuf, A, total + 64)], written.clone()).unwrap();
    let dev = Dev { buf: abuf, w: written, total };
    let mut s = NativeImages::new();
    s.refills.transfer_caps = Some(TransferCaps::default());
    for (base, image, memory) in [(w, wi, wm), (p, pi, pm)] {
        let mut e = entry(base, layout.clone(), vk::Format::R32G32_UINT, Made::Texture, 1, 2);
        e.image = image;
        e.memory = memory;
        e.width = 1920;
        e.height = 1080;
        s.surf_insert(base, e);
        s.link_overlaps(base);
    }
    s.contents.ledger.record_levels(p, 0, 0, (0, 2));
    let pool = unsafe { c.device.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2), None) }.unwrap();
    let mut sink = Sink;
    let mut micros = Vec::new();
    for round in 0..4 {
        s.mark_written_levels(w, 0, 0, (0, 2));
        assert_eq!(s.refills.refill.alias_counts[0] as usize, round + 1, "the handoff owes P's cell (0, 0) in round {round}");
        let cmd = rec.cmd();
        unsafe {
            c.device.cmd_reset_query_pool(cmd, pool, 0, 2);
            c.device.cmd_write_timestamp(cmd, vk::PipelineStageFlags::ALL_COMMANDS, pool, 0);
        }
        s.refill_view(&mut Io { arena: &dev, rec: &mut rec, holes: &mut sink }, p, (0, 0), (0, 1)).unwrap_or_else(|e| panic!("round {round}: {e}"));
        let cmd = rec.cmd();
        unsafe { c.device.cmd_write_timestamp(cmd, vk::PipelineStageFlags::ALL_COMMANDS, pool, 1) };
        rec.submit_wait().unwrap();
        let mut t = [0u64; 2];
        unsafe { c.device.get_query_pool_results(pool, 0, &mut t, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT) }.unwrap();
        micros.push((t[1] - t[0]) as f64 * f64::from(c.limits.timestamp_period) / 1000.0);
        assert!(!s.refill_view_owed(p, (0, 0), (0, 1)), "round {round}: the cell is served");
    }
    eprintln!("alias_handoff_gpu_cost: device {:?}, timestampPeriod {} ns; one handoff of a {} MB cell (sync W layer 1 to the arena, detile, copy into P layer 0): {:?} us per round (first is cold)",
        c.device_name, c.limits.timestamp_period, ss / (1 << 20), micros);
    s.active.surfaces.clear();
    unsafe {
        c.wait_idle();
        c.device.destroy_query_pool(pool, None);
        bindless::destroy_owned_image(&c.device, wi);
        bindless::destroy_owned_image(&c.device, pi);
        c.device.free_memory(wm, None);
        c.device.free_memory(pm, None);
    }
}
