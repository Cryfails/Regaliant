//! fixlive6b: the never-held rule (`images/heldlevels.rs`) for every kind of surface. A level of a held image that nothing ever wrote into it is the
//! arena's; fixlive6 asked only plain one-sample colour textures. Each kind is asked here with the route its refill has, and the kinds that
//! must change nothing (compressed, carried incomplete, a target with holes unnamed, a depth packing no guest layout has) are asked and
//! answered as before.

use super::*;
use super::refill::{Arn, entry, layout_of};
use crate::gpu::native_frame::images::sparse::{FormatSparse, Part, Residency, SparseId, Unit, make::SparseRecord, units::{LevelGeom, LevelMask}};

const BASE: u64 = 0x10_0000;

/// A store holding one surface at `base` made by `made` (3 levels), whose creating T# filled `filled`; `shape` changes the entry.
fn store(made: Made, format: vk::Format, layers: u32, filled: (u32, u32), shape: impl FnOnce(&mut Entry)) -> (NativeImages, Arn) {
    let layout = layout_of(27, 56, 512, 512, 3, layers);
    let ss = layout.slice_size;
    let mut s = NativeImages::new();
    let mut e = entry(BASE, layout, format, made, 3, layers);
    e.filled = filled;
    shape(&mut e);
    s.surf_insert(BASE, e);
    (s, Arn::new(BASE, 4 * ss as usize))
}

fn colour(shape: impl FnOnce(&mut Entry)) -> (NativeImages, Arn) {
    store(Made::Texture, vk::Format::R8G8B8A8_UNORM, 2, (0, 0), shape)
}

fn done(mut s: NativeImages) {
    s.active.surfaces.clear();
}

fn entry_of(s: &NativeImages) -> &Entry {
    &s.active.surfaces[&BASE]
}

#[test]
fn fixlive6b_every_kind_of_surface_is_asked_but_the_ones_the_engine_cannot_vouch_for() {
    // (what, the entry's shape, whether the surface is asked): levels 1 and 2 were never held by every asked kind.
    type Shape = Box<dyn FnOnce(&mut Entry)>;
    let kinds: Vec<(&str, Made, vk::Format, u32, Shape, bool)> = vec![
        ("plain", Made::Texture, vk::Format::R8G8B8A8_UNORM, 2, Box::new(|_| {}), true),
        ("volume", Made::Texture, vk::Format::R8G8B8A8_UNORM, 1, Box::new(|e| e.volume = true), true),
        ("multisampled", Made::Texture, vk::Format::R8G8B8A8_UNORM, 2, Box::new(|e| e.samples = 4), true),
        ("a target", Made::Color, vk::Format::R8G8B8A8_UNORM, 2, Box::new(|_| {}), true),
        ("a target with frame-start holes not yet named", Made::Color, vk::Format::R8G8B8A8_UNORM, 2, Box::new(|e| e.pending.push("target_dcc".to_string())), false),
        ("a depth image", Made::Depth, vk::Format::D32_SFLOAT, 1, Box::new(|_| {}), true),
        ("a depth image with a stencil plane", Made::Depth, vk::Format::D32_SFLOAT_S8_UINT, 1, Box::new(|e| e.stencil = Some((BASE + 0x100_0000, 8))), true),
        ("a depth packing no guest layout has", Made::Depth, vk::Format::D24_UNORM_S8_UINT, 1, Box::new(|_| {}), false),
        ("sparse", Made::Texture, vk::Format::R8G8B8A8_UNORM, 2, Box::new(|e| e.sparse = Some(SparseId(1))), true),
        ("dcc", Made::Texture, vk::Format::R8G8B8A8_UNORM, 2, Box::new(|e| e.dcc = true), false),
        ("metadata", Made::Texture, vk::Format::R8G8B8A8_UNORM, 2, Box::new(|e| e.metadata = true), false),
        ("incomplete", Made::Texture, vk::Format::R8G8B8A8_UNORM, 2, Box::new(|e| e.incomplete = true), false),
    ];
    for (what, made, format, layers, shape, asked) in kinds {
        let (s, _a) = store(made, format, layers, (0, 0), shape);
        let mask = s.never_held_mask(BASE, entry_of(&s), META_TEXTURE);
        assert_eq!(mask, if asked { 0b110 } else { 0 }, "{what}");
        assert_eq!(s.serves_never_held(BASE, (1, 2), (0, 1), META_TEXTURE), asked, "{what}");
        done(s);
    }
}

#[test]
fn fixlive6b_a_volumes_never_held_levels_are_served_by_the_refill_and_a_written_one_keeps_the_base_level_rule() {
    let (mut s, a) = store(Made::Texture, vk::Format::R8G8B8A8_UNORM, 1, (0, 0), |e| e.volume = true);
    s.refills.transfer_caps = Some(TransferCaps::default());
    let cells = s.never_held_cells(&a, BASE, (1, 2), (0, 1), META_TEXTURE).expect("the arena's cells");
    assert_eq!(cells, vec![(1, 0), (2, 0)], "a volume's cell is (level, 0)");
    s.owe_never_held(BASE, cells);
    // The refill's stride rule takes a volume's base level for a cell a write marked; a never-held cell is the thick layout's own detile, so the
    // levels past the base are planned.
    let plan = s.refill_plan(&a, BASE, (1, 2), (0, 1), TransferCaps::default(), &|| true).unwrap().expect("a plan");
    assert_eq!(plan.cells.iter().map(|c| (c.level, c.layer)).collect::<Vec<_>>(), vec![(1, 0), (2, 0)]);
    s.refills.refill.stale.clear();
    // Must change nothing: a cell some write marked keeps the rule (the volume's level past the base is not a refill cell: `image_memory_write_not_applied`).
    s.refill_mark_cells(BASE, &[(1, 0)].into_iter().collect());
    assert_eq!(s.refill_plan(&a, BASE, (1, 1), (0, 1), TransferCaps::default(), &|| true).unwrap_err(), name::IMAGE_MEMORY_WRITE_NOT_APPLIED);
    // A never-held cell beside a written one: the rule stands for the whole want (one cell the volume rule refuses refuses the plan).
    let added = s.owe_never_held(BASE, vec![(2, 0)]);
    assert_eq!(added, vec![(2, 0)]);
    assert_eq!(s.refill_plan(&a, BASE, (1, 2), (0, 1), TransferCaps::default(), &|| true).unwrap_err(), name::IMAGE_MEMORY_WRITE_NOT_APPLIED);
    // A volume's base level, written or never held, is served as before.
    s.refills.refill.stale.clear();
    s.refill_mark_cells(BASE, &[(0, 0)].into_iter().collect());
    assert_eq!(s.refill_plan(&a, BASE, (0, 0), (0, 1), TransferCaps::default(), &|| true).unwrap().expect("plan").cells.len(), 1);
    done(s);
}

#[test]
fn fixlive6b_a_multisampled_image_is_served_by_the_refills_kernel_or_refused_by_its_own_name() {
    let (mut s, _a) = store(Made::Texture, vk::Format::R8G8B8A8_UNORM, 2, (0, 0), |e| { e.samples = 4; e.msaa_storage = true; });
    // A device with no multisample kernels: the view is refused by the refill's name for it (Vulkan: `vkCmdCopyBufferToImage` needs one sample).
    s.refills.transfer_caps = Some(TransferCaps::default());
    assert_eq!(s.never_held_refusal(entry_of(&s)), Some(name::IMAGE_MSAA_COPY));
    // A device that offers them, for an image made with the storage use: served.
    s.refills.transfer_caps = Some(TransferCaps { msaa_kernels: true, ..TransferCaps::default() });
    assert_eq!(s.never_held_refusal(entry_of(&s)), None);
    done(s);
    // Must change nothing: a one-sample image has no such refusal whatever the device offers.
    let (mut s, _a) = colour(|_| {});
    s.refills.transfer_caps = Some(TransferCaps::default());
    assert_eq!(s.never_held_refusal(entry_of(&s)), None);
    done(s);
}

#[test]
fn fixlive6b_a_target_is_served_once_its_holes_are_named_and_keeps_its_answer_before() {
    let (s, a) = store(Made::Color, vk::Format::R8G8B8A8_UNORM, 2, (0, 0), |_| {});
    assert_eq!(s.never_held_cells(&a, BASE, (1, 2), (0, 2), META_TEXTURE), Some(vec![(1, 0), (1, 1), (2, 0), (2, 1)]));
    done(s);
    // A level the target's draws wrote (recorded, refused or only attempted) is written, as for any surface.
    let (mut s, a) = store(Made::Color, vk::Format::R8G8B8A8_UNORM, 2, (0, 0), |_| {});
    s.contents.ledger.attempted.insert((BASE, 1));
    assert_eq!(s.never_held_mask(BASE, entry_of(&s), META_TEXTURE), 0b100);
    assert!(s.never_held_cells(&a, BASE, (1, 2), (0, 2), META_TEXTURE).is_none(), "a view that meets a written, unproven level keeps its refusal");
    assert_eq!(s.never_held_cells(&a, BASE, (2, 2), (0, 2), META_TEXTURE), Some(vec![(2, 0), (2, 1)]));
    done(s);
    let (s, a) = store(Made::Color, vk::Format::R8G8B8A8_UNORM, 2, (0, 0), |e| e.pending.push("target_htile".to_string()));
    assert!(s.never_held_cells(&a, BASE, (1, 2), (0, 2), META_TEXTURE).is_none());
    done(s);
}

#[test]
fn fixlive6b_a_depth_planes_never_held_levels_are_skipped_by_the_sync_and_never_served_by_a_view() {
    let (mut s, a) = store(Made::Depth, vk::Format::D32_SFLOAT, 1, (0, 0), |_| {});
    assert_eq!(s.never_held_mask(BASE, entry_of(&s), META_TEXTURE), 0b110);
    // A T# of the depth plane has no per-level check (`depth_plane_surface`): nothing is served for it, whatever the arena holds.
    assert!(s.never_held_cells(&a, BASE, (1, 2), (0, 1), META_TEXTURE).is_none());
    // A level a draw wrote is held: the sync's mask leaves only the level nothing wrote.
    s.contents.ledger.record_levels(BASE, 1, 1, (0, 1));
    assert_eq!(s.never_held_mask(BASE, entry_of(&s), META_TEXTURE), 0b100);
    done(s);
}

/// A sparse record whose mask has the cell (layer 0, level 1) resident and every other cell of the 2 layers x 3 levels unbacked.
fn sparse_record(layout: &NativeLayout) -> SparseRecord {
    let fs = FormatSparse { granularity: [128, 128, 1], flags: vk::SparseImageFormatFlags::empty(), first_tail_lod: 3, tail_size: 0, tail_offset: 0, tail_stride: 0 };
    let units = vec![(Part::Unit(Unit { layer: 0, level: 1, block: None, slab: 0 }), Residency::Resident)];
    SparseRecord {
        image: vk::Image::null(), fs, block_bytes: 65536, memory_type_bits: 1, levels: 3, layers: 2, compressed: false, block_mode: false,
        geom: LevelGeom::of(layout), extra: Default::default(), stencil: None, mask: LevelMask::of(&units, 2, 3, &fs), units, view: None,
    }
}

#[test]
fn fixlive6b_a_sparse_images_resident_cells_are_the_arenas_and_the_unbacked_ones_are_the_devices_value() {
    let (mut s, a) = colour(|e| e.sparse = Some(SparseId(1)));
    let layout = entry_of(&s).layout.clone().unwrap();
    s.sparse.insert(SparseId(1), sparse_record(&layout));
    let (cells, unbound) = s.never_held_cells_of(&a, BASE, (1, 2), (0, 2), META_TEXTURE).expect("cells");
    assert_eq!(cells, vec![(1, 0)], "the resident cell is copied from the arena");
    assert_eq!(unbound, vec![(1, 1), (2, 0), (2, 1)], "no page backs the others: the device's value, proven as the creation proves it");
    // A cell the page table makes resident whose guest bytes are partly non-resident is not the arena's: the old answer stands.
    let ss = entry_of(&s).slice.unwrap();
    let run = crate::gpu::native_frame::issue::seam::fakes::OneRun { base: BASE, bytes: vec![0; 4 * ss as usize], save_holes: Vec::new() };
    let (lo, hi) = match entry_of(&s).reach(Some((1, 1, (0, 1)))) { Reach::Spans(v) => v[0], other => panic!("{other:?}") };
    let part = super::NonRes { run, nonres: vec![(lo + 1, lo + 2)] };
    assert!(hi > lo + 2);
    assert!(s.never_held_cells_of(&part, BASE, (1, 1), (0, 1), META_TEXTURE).is_none());
    // Must change nothing: the same image with no sparse record is a plain one (every cell is the arena's, none is the device's).
    let (s2, a2) = colour(|_| {});
    let (cells, unbound) = s2.never_held_cells_of(&a2, BASE, (1, 2), (0, 2), META_TEXTURE).expect("cells");
    assert_eq!((cells.len(), unbound.len()), (4, 0));
    done(s);
    done(s2);
}

#[test]
fn fixlive6b_a_cell_already_proven_is_not_served_again() {
    let (mut s, a) = colour(|_| {});
    s.contents.ledger.initialize_cell((BASE, 1, 0));
    assert_eq!(s.never_held_cells(&a, BASE, (1, 1), (0, 2), META_TEXTURE), Some(vec![(1, 1)]), "layer 0 of level 1 is proven by an earlier serve");
    done(s);
}
