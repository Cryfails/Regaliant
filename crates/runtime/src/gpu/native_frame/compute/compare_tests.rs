//! Tests of the comparing sampler of a compute dispatch (`compare.rs`). No game, no GPU: made-up programs, slots, bound resources and
//! device reports.

use super::compare::*;
use super::*;
use crate::gpu::native_frame::draw::refusal as dref;
use crate::gpu::native_frame::issue::seam::Io;
use crate::gpu::native_pass::rres_sampler as rs;
use ash::vk::Handle;

fn row(res: u32, binding: u32, unsupported: Option<&'static str>) -> ResSlot {
    ResSlot { res, binding, spec: ResSpec::Buffer { format: 0, dst_sel: 0 }, unsupported, mips: false, address: false }
}

fn slots(rows: Vec<ResSlot>) -> ComputeSlots {
    ComputeSlots { sgpr: 0, res: rows, watchdog: None, bindings: 0 }
}

/// An image instruction of the table's name, 2D, dmask 1: the two words of a MIMG instruction.
fn mimg(name: &str) -> Vec<u32> {
    let op = rdna::tables::MIMG.iter().find(|(_, x)| x.split('/').next() == Some(name)).unwrap_or_else(|| panic!("{name} is not a MIMG name")).0 as u32;
    assert!(op < 0x80, "{name}");
    vec![0xF000_0000 | (op & 0x7F) << 18 | 1 << 8 | 1 << 3, 0]
}

/// The compare pairs of a program of the given instructions: instruction `k` reads image `k` through sampler `10 + k`; `image_load` has no sampler.
fn pairs_of_program(names: &[&str]) -> Vec<(usize, usize)> {
    let code: Vec<u32> = names.iter().flat_map(|n| mimg(n)).collect();
    let insts = rdna::decode_program(&code).unwrap();
    assert_eq!(insts.len(), names.len());
    let mut plan = Plan::default();
    for (k, (inst, name)) in insts.iter().zip(names).enumerate() {
        assert_eq!(inst.name(), Some(*name));
        plan.inst_res.insert(inst.pc, (k, if *name == "image_load" { None } else { Some(10 + k) }));
    }
    compare_pairs(&insts, &plan)
}

#[test]
fn a_compare_instruction_pairs_its_image_and_sampler_and_a_plain_sample_pairs_nothing() {
    // Every form that carries the modifier `c` (RDNA2 ISA MIMG opcodes): the sample and gather families.
    let compared = ["image_sample_c", "image_sample_c_lz", "image_sample_c_l", "image_sample_c_cl", "image_sample_c_b", "image_sample_c_o", "image_gather4_c", "image_gather4_c_lz"];
    let pairs = pairs_of_program(&compared);
    assert_eq!(pairs, (0..compared.len()).map(|k| (k, 10 + k)).collect::<Vec<_>>());
    // The must-change-nothing case: plain samples (including `cl`, the clamp modifier, and `d_cl`), a plain gather, a lod query and a load.
    let plain = ["image_sample", "image_sample_cl", "image_sample_lz", "image_sample_d_cl", "image_gather4", "image_gather4_lz", "image_get_lod", "image_load"];
    assert_eq!(pairs_of_program(&plain), vec![]);
    // Mixed: only the compare instruction's pair, by its own image and sampler.
    assert_eq!(pairs_of_program(&["image_sample", "image_sample_c", "image_load", "image_gather4"]), vec![(1, 11)]);
}

#[test]
fn a_pair_is_listed_once_and_in_order() {
    let mut inst_res = HashMap::new();
    inst_res.insert(0u32, (3usize, Some(7usize)));
    inst_res.insert(2, (3, Some(7)));
    inst_res.insert(4, (1, Some(9)));
    inst_res.insert(6, (0, Some(2)));
    inst_res.insert(8, (5, None));
    let name = |pc: u32| match pc {
        0 | 2 | 4 => Some("image_sample_c"),
        6 => Some("image_sample"),
        8 => Some("image_sample_c"),
        _ => None,
    };
    assert_eq!(pairs_of(&inst_res, name), vec![(1, 9), (3, 7)]);
}

/// A device that is not a particular card: it reports which formats it can depth-compare, and which sampler objects it was asked for.
#[derive(Default)]
struct Device {
    depth_formats: Vec<vk::Format>,
    plain: Vec<[u32; 4]>,
    made: Vec<([u32; 4], bool, Option<(u16, bool)>)>,
    /// The whole `SampleUses` of each `sampler_compare` call.
    uses: Vec<SampleUses>,
}

impl ImageStore for Device {
    fn texture(&mut self, _io: &mut Io<'_>, _t: &[u32; 8], _write: bool) -> Result<Surface, &'static str> {
        Err("image_unresolved")
    }
    fn color_target(&mut self, _io: &mut Io<'_>, _regs: &Regs, _slot: u32) -> Result<Surface, &'static str> {
        Err("image_unresolved")
    }
    fn depth_target(&mut self, _io: &mut Io<'_>, _regs: &Regs) -> Result<Surface, &'static str> {
        Err("image_unresolved")
    }
    fn sampler(&mut self, s: &[u32; 4]) -> Result<vk::Sampler, &'static str> {
        self.plain.push(*s);
        Ok(vk::Sampler::from_raw(100))
    }
    fn sampler_compare(&mut self, s: &[u32; 4], compare: bool, uses: rs::SampleUses) -> Result<vk::Sampler, &'static str> {
        self.made.push((*s, compare, uses.border_dst_sel));
        self.uses.push(uses);
        Ok(vk::Sampler::from_raw(200 + u64::from(compare)))
    }
    fn depth_compare_format(&mut self, format: vk::Format) -> bool {
        self.depth_formats.contains(&format)
    }
    fn compare_snapshot(&mut self, _io: &mut Io<'_>, _words: &[u32; 8], source: Surface) -> Result<Option<Surface>, &'static str> {
        let depth = vk::ImageAspectFlags::DEPTH;
        Ok(self.depth_formats.contains(&vk::Format::D16_UNORM).then_some(Surface {
            format: vk::Format::D16_UNORM, aspect: depth, image_aspect: depth,
            image: vk::Image::from_raw(3), view: vk::ImageView::from_raw(4), ..source
        }))
    }
    fn written(&self, _base: u64) -> Option<Surface> {
        None
    }
}

const CAPS: rs::SamplerCaps = rs::SamplerCaps { mirror_once: true, max_lod_bias: 15.0, max_anisotropy: 16.0, anisotropy: true, non_seamless: false };

#[test]
fn every_depth_compare_func_of_the_s_number_becomes_its_vulkan_compare_op_and_reaches_the_sampler_whole() {
    // RDNA2 ISA 8.2.7 Table 46: 0 never, 1 less, 2 equal, 3 less or equal, 4 greater, 5 not equal, 6 greater or equal, 7 always.
    let table = [
        vk::CompareOp::NEVER,
        vk::CompareOp::LESS,
        vk::CompareOp::EQUAL,
        vk::CompareOp::LESS_OR_EQUAL,
        vk::CompareOp::GREATER,
        vk::CompareOp::NOT_EQUAL,
        vk::CompareOp::GREATER_OR_EQUAL,
        vk::CompareOp::ALWAYS,
    ];
    for (func, op) in table.iter().enumerate() {
        // A trilinear wrap S# with DEPTH_COMPARE_FUNC `func` (word 0 bits 14:12).
        let words = [(func as u32) << 12, 2048 << 12, (2 << 26) | (1 << 22) | (1 << 20), 0];
        // The sampler is made from the S# and the compare flag: compareEnable on, this op.
        let ci = rs::create_info(&rs::decode(words, true, CAPS).unwrap());
        assert_eq!((ci.compare_enable, ci.compare_op), (vk::TRUE, *op), "func {func}");
        // The dispatch asks the image store for exactly that: the S# whole, the compare flag, no border mapping.
        let mut dev = Device::default();
        let s = sampler_of(&mut dev, &words, true, SampleUses::default()).unwrap();
        assert_eq!(s, vk::Sampler::from_raw(201));
        assert_eq!(dev.made, vec![(words, true, None)], "func {func}");
        assert!(dev.plain.is_empty());
        // The plain form of the same S# has no comparison, whatever the function field holds.
        let plain = rs::create_info(&rs::decode(words, false, CAPS).unwrap());
        assert_eq!(plain.compare_enable, vk::FALSE, "func {func}");
    }
    // A value the field cannot hold does not exist: three bits.
    assert_eq!(table.len(), 8);
}

#[test]
fn a_plain_sampler_is_made_as_before_and_a_border_mapping_goes_through_unchanged() {
    let words = [0, 2048 << 12, 1 << 20, 0];
    let mut dev = Device::default();
    assert_eq!(sampler_of(&mut dev, &words, false, SampleUses::default()).unwrap(), vk::Sampler::from_raw(100));
    assert_eq!((dev.plain.as_slice(), dev.made.len()), (&[words][..], 0));
    // A plain sampler under a border mapping: the store's used-sampler path, not the comparing one.
    let map = Some((0x4f1, true));
    assert_eq!(sampler_of(&mut dev, &words, false, SampleUses { border_dst_sel: map, ..Default::default() }).unwrap(), vk::Sampler::from_raw(200));
    assert_eq!(dev.made, vec![(words, false, map)]);
    // The comparing form under the same mapping carries both.
    sampler_of(&mut dev, &words, true, SampleUses { border_dst_sel: map, ..Default::default() }).unwrap();
    assert_eq!(dev.made.last(), Some(&(words, true, map)));
}

#[test]
fn a_comparing_row_is_bound_where_a_compare_pair_names_its_sampler_and_stays_refused_where_none_does() {
    // Sampler resource 1: the comparing form only; resource 3: both forms (either order); resource 5: a plain row.
    let s = slots(vec![row(0, 1, None), row(1, 2, Some(SLOT)), row(3, 4, None), row(3, 5, Some(SLOT)), row(4, 6, Some(SLOT)), row(4, 7, None), row(5, 8, None)]);
    let pairs = [(0usize, 1usize), (0, 3), (2, 4)];
    // Paired: no reason.
    for res in [1, 3, 4] {
        assert_eq!(unsupported(&s, res, &pairs), None, "res {res}");
    }
    // Not paired: the lowering's name, whichever row of the resource holds it.
    for res in [1, 3, 4] {
        assert_eq!(unsupported(&s, res, &[]), Some("compare_sampler"), "res {res}");
        assert_eq!(unsupported(&s, res, &[(0, 99)]), Some("compare_sampler"), "res {res}");
    }
    // A resource with a plain row only is unchanged by any pair list (the must-change-nothing case).
    assert_eq!(unsupported(&s, 5, &[]), None);
    assert_eq!(unsupported(&s, 5, &pairs), None);
    assert_eq!(unsupported(&s, 0, &pairs), None);
    // Another lowering name stays refused, with or without a pair.
    let alt = slots(vec![row(1, 2, Some("image_alt")), row(2, 3, Some("storage_mips"))]);
    assert_eq!(unsupported(&alt, 1, &[(0, 1)]), Some("image_alt"));
    assert_eq!(unsupported(&alt, 2, &[(0, 2)]), Some("storage_mips"));
    // A resource the slots do not hold says nothing here (the walk refuses it as a missing slot).
    assert_eq!(unsupported(&s, 9, &pairs), None);
}

#[test]
fn a_sampler_has_one_binding_for_each_row_the_store_made_for_it() {
    let s = slots(vec![row(0, 1, None), row(1, 2, Some(SLOT)), row(3, 4, None), row(3, 5, Some(SLOT)), row(4, 6, Some(SLOT)), row(4, 7, None)]);
    assert_eq!(sampler_rows(&s, 0), vec![Row { binding: 1, compare: false }]);
    assert_eq!(sampler_rows(&s, 1), vec![Row { binding: 2, compare: true }]);
    assert_eq!(sampler_rows(&s, 3), vec![Row { binding: 4, compare: false }, Row { binding: 5, compare: true }]);
    assert_eq!(sampler_rows(&s, 4), vec![Row { binding: 6, compare: true }, Row { binding: 7, compare: false }]);
    assert_eq!(sampler_rows(&s, 8), vec![]);
    // The comparing row of a sampler a shader of the frame wrote is refused by name; a plain one is not (the resolver serves it).
    assert_eq!(gpu_refusal(&s, 1), Some(GPU_RESOLVED));
    assert_eq!(gpu_refusal(&s, 3), Some(GPU_RESOLVED));
    assert_eq!(gpu_refusal(&s, 0), None);
}

#[test]
fn the_comparing_dwords_of_a_pair_row_follow_the_plain_ones() {
    assert_eq!((pair_row_shift(false, false), pair_row_shift(true, false)), (0, 1));
    assert_eq!((pair_row_shift(false, true), pair_row_shift(true, true)), (0, tr::IMAGE_TABLE_LEN as usize));
    // The width of a pair's row in the translation is the sum of both forms (one dword each; a table: `IMAGE_TABLE_LEN` each).
    let plan = Plan::default();
    assert_eq!(tr::pair_width(&plan, (0, 0)), 2);
}

fn surface(format: vk::Format, aspect: vk::ImageAspectFlags) -> Surface {
    Surface {
        base: 0x4000,
        image: vk::Image::from_raw(1),
        view: vk::ImageView::from_raw(2),
        format,
        extent: vk::Extent3D { width: 4, height: 4, depth: 1 },
        aspect,
        image_aspect: aspect,
    }
}

/// A T# whose word 3 has TYPE `ty` (bits 31:28) and DST_SEL_X `x` (bits 2:0).
fn tsharp(ty: u32, x: u32) -> [u32; 8] {
    [0x1000, 0, 0, ty << 28 | x, 0, 0, 0, 0]
}

fn image(res: usize, t: [u32; 8], s: Surface, written: bool) -> Bound {
    Bound::Image { runtime_word: None, res, binding: 1, surface: s, written, words: t }
}

fn name_of(r: Result<(), Why>) -> Option<&'static str> {
    r.err().map(|w| w.verdict)
}

#[test]
fn compare_snapshot_only_replaces_an_unsupported_direct_compare_view() {
    use crate::gpu::native_frame::issue::seam::fakes::{HoleList, NoteRecorder, OneRun};
    let arena = OneRun { base: 0, bytes: vec![], save_holes: vec![] };
    let mut rec = NoteRecorder::default();
    let mut holes = HoleList::default();
    let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
    let pairs = [(0, 2)];
    let slots = slots(vec![row(2, 5, Some(SLOT))]);
    let mut dev = Device { depth_formats: vec![vk::Format::D16_UNORM], ..Default::default() };
    let color = surface(vk::Format::R16_UNORM, vk::ImageAspectFlags::COLOR);
    let t = [0x40, 0xc0700000, 0x0005c00b, 0x90900204, 0, 0x00700000, 0, 0];
    let mut bound = [image(0, t, color, false), image(1, t, color, false)];
    assert_eq!(name_of(check_views(&pairs, &slots, &bound, &mut dev)), Some(dref::COMPARE_ON_COLOR_FORMAT));
    let private = prepare_snapshots(&pairs, &slots, &mut bound, &mut dev, &mut io, None).ok().unwrap();
    assert_eq!(private, [vk::ImageView::from_raw(4)]);
    assert_eq!(name_of(check_views(&pairs, &slots, &bound, &mut dev)), None);
    assert!(matches!(&bound[1], Bound::Image { surface, .. } if *surface == color));
    dev.depth_formats.push(vk::Format::R16_UNORM);
    bound[0] = image(0, t, color, false);
    assert!(prepare_snapshots(&pairs, &slots, &mut bound, &mut dev, &mut io, None).ok().unwrap().is_empty());
}

#[test]
fn compare_snapshot_refuses_writers_of_the_same_range_and_keeps_adjacent_buffers() {
    let resource = GuestRange { base: 4096, len: 256 };
    let binding = |base, written| Bound::Buffer {
        res: 2, binding: 3, placed: Placed { buf: None, range: GuestRange { base, len: 16 }, offset: 0, vk_range: 16, bias: 0 },
        stride: 0, limit: 0, count: 0, back: 0, written, texel: None,
    };
    let dev = Device::default();
    assert_eq!(snapshot_conflict(&[binding(4351, true)], &dev, resource),
        Some((2, "buffer", Ok(GuestRange { base: 4351, len: 16 }))));
    assert_eq!(snapshot_conflict(&[binding(4352, true), binding(4096, false)], &dev, resource), None);
    let writer = image(8, [0; 8], surface(vk::Format::R16_UNORM, vk::ImageAspectFlags::COLOR), true);
    assert!(matches!(snapshot_conflict(&[writer], &dev, resource), Some((8, "image", Err(_)))));
}

#[test]
fn compare_snapshot_reason_is_local_to_one_attempt_and_keeps_the_first_failure() {
    snapshot_blocked(|| panic!("inactive trace must not format"));
    let (result, reason) = with_snapshot_reason(|| {
        snapshot_blocked(|| "coverage".to_owned());
        snapshot_blocked(|| panic!("first cause wins"));
        None::<Surface>
    });
    assert!(result.is_none());
    assert_eq!(reason, "coverage");
    assert_eq!(with_snapshot_reason(|| 7), (7, String::new()));
    snapshot_blocked(|| panic!("trace leaked after the call"));
}

#[test]
fn the_view_of_a_compare_pair_is_checked_as_the_draw_lane_checks_it() {
    let s = slots(vec![row(2, 5, Some(SLOT))]);
    let pairs = [(0usize, 2usize)];
    let depth = surface(vk::Format::D32_SFLOAT, vk::ImageAspectFlags::DEPTH);
    let color = surface(vk::Format::R32_SFLOAT, vk::ImageAspectFlags::COLOR);
    // Made-up device reports: one that depth-compares D32 only, one that also does R32, one that does neither.
    let mut d32 = Device { depth_formats: vec![vk::Format::D32_SFLOAT], ..Default::default() };
    let mut both = Device { depth_formats: vec![vk::Format::D32_SFLOAT, vk::Format::R32_SFLOAT], ..Default::default() };
    let mut none = Device::default();
    let run = |dev: &mut Device, t: [u32; 8], surf: Surface| name_of(check_views(&pairs, &s, &[image(0, t, surf, false)], dev));
    // A depth view with the feature, R in x: accepted, on every T# type that can be compared (2D, cube, 2D array).
    for ty in [9, 11, 13] {
        assert_eq!(run(&mut d32, tsharp(ty, 4), depth), None, "type {ty}");
    }
    // Every other T# TYPE is no image of a comparison (3D, 1D, multisampled, buffer-like, unknown): refused by name, first.
    for ty in (0..16).filter(|t| ![9, 11, 13].contains(t)) {
        assert_eq!(run(&mut d32, tsharp(ty, 4), depth), Some(dref::COMPARE_SAMPLER_NOT_DEPTH), "type {ty}");
        assert_eq!(run(&mut none, tsharp(ty, 3), color), Some(dref::COMPARE_SAMPLER_NOT_DEPTH), "type {ty}");
    }
    // A depth view whose format has no depth-comparison feature on this device.
    assert_eq!(run(&mut none, tsharp(9, 4), depth), Some(dref::COMPARE_SAMPLER_FORMAT));
    // A colour view: refused unless the device reports the feature for its format.
    assert_eq!(run(&mut d32, tsharp(9, 4), color), Some(dref::COMPARE_ON_COLOR_FORMAT));
    assert_eq!(run(&mut none, tsharp(9, 4), color), Some(dref::COMPARE_ON_COLOR_FORMAT));
    assert_eq!(run(&mut both, tsharp(9, 4), color), None);
    // The stencil plane of a depth image is no depth view: it takes the colour branch's rule.
    let stencil = surface(vk::Format::D32_SFLOAT_S8_UINT, vk::ImageAspectFlags::STENCIL);
    assert_eq!(run(&mut d32, tsharp(9, 4), stencil), Some(dref::COMPARE_ON_COLOR_FORMAT));
    // DST_SEL_X: only R (4) is the one compared value; every other selector (0 zero, 1 one, 2 and 3 reserved, 5 to 7 G, B, A) is refused.
    for x in (0..8).filter(|x| *x != 4) {
        assert_eq!(run(&mut d32, tsharp(9, x), depth), Some(dref::COMPARE_SAMPLER_SWIZZLE), "dst_sel_x {x}");
    }
    // The format check comes before the swizzle: the first fault names itself.
    assert_eq!(run(&mut none, tsharp(9, 1), depth), Some(dref::COMPARE_SAMPLER_FORMAT));
    // The refusal names the surface's base.
    let w = check_views(&pairs, &s, &[image(0, tsharp(9, 4), color, false)], &mut none).unwrap_err();
    assert_eq!(w.addr, Some(0x4000));
}

#[test]
fn the_checks_run_only_for_a_pair_whose_sampler_has_a_comparing_row_and_name_an_image_they_cannot_see() {
    let mut none = Device::default();
    let depth = surface(vk::Format::D32_SFLOAT, vk::ImageAspectFlags::DEPTH);
    let bad = tsharp(10, 0);
    // The must-change-nothing case: a sampler with a plain row only has nothing to check (its pair is a plain sample's).
    let plain = slots(vec![row(2, 5, None)]);
    assert_eq!(name_of(check_views(&[(0, 2)], &plain, &[image(0, bad, depth, false)], &mut none)), None);
    assert_eq!(name_of(check_views(&[], &slots(vec![row(2, 5, Some(SLOT))]), &[], &mut none)), None);
    let s = slots(vec![row(2, 5, Some(SLOT))]);
    // An image no bound resource holds (a descriptor a shader of the frame wrote has no T# here).
    assert_eq!(name_of(check_views(&[(0, 2)], &s, &[], &mut none)), Some(VIEW_UNRESOLVED));
    assert_eq!(name_of(check_views(&[(0, 2)], &s, &[image(1, bad, depth, false)], &mut none)), Some(VIEW_UNRESOLVED));
    // An image the dispatch also stores to is no depth-compare view.
    let mut d32 = Device { depth_formats: vec![vk::Format::D32_SFLOAT], ..Default::default() };
    assert_eq!(name_of(check_views(&[(0, 2)], &s, &[image(0, tsharp(9, 4), depth, true)], &mut d32)), Some(IMAGE_WRITTEN));
    // One good pair and one bad one: the bad one refuses.
    let two = slots(vec![row(2, 5, Some(SLOT)), row(3, 6, Some(SLOT))]);
    let bound = [image(0, tsharp(9, 4), depth, false), image(1, tsharp(9, 2), depth, false)];
    assert_eq!(name_of(check_views(&[(0, 2), (1, 3)], &two, &bound, &mut d32)), Some(dref::COMPARE_SAMPLER_SWIZZLE));
    assert_eq!(name_of(check_views(&[(0, 2)], &two, &bound, &mut d32)), None);
}

#[test]
fn every_entry_of_an_image_table_read_with_a_comparing_sampler_is_checked() {
    let s = slots(vec![row(2, 5, Some(SLOT))]);
    let depth = surface(vk::Format::D32_SFLOAT, vk::ImageAspectFlags::DEPTH);
    let mut d32 = Device { depth_formats: vec![vk::Format::D32_SFLOAT], ..Default::default() };
    let table = |entries: Vec<(u32, [u32; 8], Surface)>| Bound::Table { res: 0, binding: 3, spec: ResSpec::Buffer { format: 0, dst_sel: 0 }, entries, failed: Vec::new(), len: 64, classed: None };
    let ok = table(vec![(0, tsharp(9, 4), depth), (5, tsharp(13, 4), depth)]);
    assert_eq!(name_of(check_views(&[(0, 2)], &s, &[ok], &mut d32)), None);
    let bad = table(vec![(0, tsharp(9, 4), depth), (5, tsharp(9, 6), depth)]);
    assert_eq!(name_of(check_views(&[(0, 2)], &s, &[bad], &mut d32)), Some(dref::COMPARE_SAMPLER_SWIZZLE));
}

/// `sampler_of` hands the proof of a dispatch whole to the store, and only an S# with nothing to prove, no mapping and no comparison takes the
/// plain path (the same sampler object as before).
#[test]
fn a_sampler_with_a_proof_goes_through_the_used_path_whole() {
    let words = [0, 2048 << 12, (1 << 24) | (2 << 26) | (1 << 22) | (1 << 20), 0];
    let mut dev = Device::default();
    let proof = SampleUses { non_volume: true, perf_mod: Some(7), ..Default::default() };
    assert_eq!(sampler_of(&mut dev, &words, false, proof).unwrap(), vk::Sampler::from_raw(200));
    assert_eq!(dev.uses, vec![proof]);
    assert!(dev.plain.is_empty());
    assert_eq!(sampler_of(&mut dev, &words, false, SampleUses::default()).unwrap(), vk::Sampler::from_raw(100));
    assert_eq!(dev.plain, vec![words]);
}

fn t_of(ty: u32, perf_mod: u32) -> [u32; 8] {
    [0x1000 + ty, 0, 0, (ty << 28) | 4, 0, perf_mod << 20, 0, 0]
}

fn bare_surface() -> Surface {
    Surface {
        base: 0,
        image: vk::Image::null(),
        view: vk::ImageView::null(),
        format: vk::Format::R8G8B8A8_UNORM,
        extent: vk::Extent3D { width: 4, height: 4, depth: 1 },
        aspect: vk::ImageAspectFlags::COLOR,
        image_aspect: vk::ImageAspectFlags::COLOR,
    }
}

fn mimg_dims(dims: &[u8]) -> tr::MimgFacts {
    tr::MimgFacts { dims: dims.iter().copied().collect(), ..Default::default() }
}

/// A dispatch whose sampler is held per pair (`sampler_row_proof`): the bind row of the sampler, which the program never reads, takes the
/// perf_mod of the first T# the CPU holds when its images differ (each pair row has the sampler of its own image, `perf_mod_of_use`); with one
/// perf_mod, or an S# with no secondary bias, or a sampler not held per pair, the row is what `sampler_uses` found. `force_degamma` (S# word 0
/// bit 20, RDNA2 ISA Table 46) is read only when every image resource of the S# is viewed as the sRGB twin (`srgb`), else it is
/// `texture_force_degamma_mixed_uses`; an S# without the bit never is, whatever `srgb` holds (the must-change-nothing case).
#[test]
fn a_dispatch_gives_the_bind_row_of_a_paired_sampler_a_perf_mod_and_reads_force_degamma_under_the_srgb_views() {
    let mut plan = Plan::default();
    plan.inst_res.insert(0, (0, Some(5)));
    plan.inst_res.insert(2, (1, Some(5)));
    plan.inst_res.insert(4, (2, Some(5)));
    let image = |res: usize, t: [u32; 8]| Bound::Image { runtime_word: None, res, binding: 0, surface: bare_surface(), written: false, words: t };
    let table = |res: usize, ts: &[[u32; 8]]| Bound::Table {
        res, binding: 0, spec: ResSpec::Buffer { format: 0, dst_sel: 0 },
        entries: ts.iter().enumerate().map(|(k, t)| (k as u32, *t, bare_surface())).collect(), failed: Vec::new(), len: ts.len() as u32, classed: None,
    };
    let (plain, sec) = ([0u32; 4], [0u32, 0, 1 << 14, 0]);
    let set = [1u32 << 20, 0, 0, 0];
    let mixed = vec![image(0, t_of(9, 7)), image(1, t_of(9, 5)), table(2, &[t_of(9, 3)])];
    let base = SampleUses::default();
    let proof = |bound: &[Bound], srgb: &[bool], words: [u32; 4], paired: bool| sampler_row_proof(&plan, bound, srgb, 5, words, paired, base, |_| false);
    // Images of perf_mod 7, 5 and 3: no one value (`sampler_uses` found none); a paired sampler's bind row takes the first, a fixed one stays none.
    assert_eq!(proof(&mixed, &[], sec, true).unwrap().perf_mod, Some(7));
    assert_eq!(proof(&mixed, &[], sec, false).unwrap().perf_mod, None);
    // A value `sampler_uses` found is kept; no secondary bias gives none; no T# the CPU holds gives none.
    let found = SampleUses { perf_mod: Some(2), ..Default::default() };
    assert_eq!(sampler_row_proof(&plan, &mixed, &[], 5, sec, true, found, |_| false).unwrap().perf_mod, Some(2));
    assert_eq!(proof(&mixed, &[], plain, true).unwrap(), base);
    assert_eq!(proof(&[], &[], sec, true).unwrap().perf_mod, None);
    // A table's first entry is the first T# of a table image.
    assert_eq!(sampler_row_proof(&plan, &[table(0, &[t_of(9, 4), t_of(9, 6)])], &[], 5, sec, true, base, |_| false).unwrap().perf_mod, Some(4));
    // force_degamma: every image resource of sampler 5 (0, 1 and 2) must be an sRGB view.
    assert!(proof(&mixed, &[true, true, true], set, false).unwrap().degamma_view);
    for srgb in [&[true, true, false][..], &[true, false, true], &[][..], &[false, false, false]] {
        assert_eq!(proof(&mixed, srgb, set, false), Err(crate::gpu::native_frame::images::name::TEXTURE_DEGAMMA_MIXED), "{srgb:?}");
    }
    // No instruction uses a sampler 6: nothing to view, refused.
    assert_eq!(sampler_row_proof(&plan, &mixed, &[true, true, true], 6, set, false, base, |_| false), Err(crate::gpu::native_frame::images::name::TEXTURE_DEGAMMA_MIXED));
    // No bit: unchanged whatever the views hold.
    for srgb in [&[true, true, true][..], &[], &[false, true, false]] {
        assert!(!proof(&mixed, srgb, plain, false).unwrap().degamma_view);
    }
}

/// The `force_degamma` flags of a dispatch's image (`dispatch_degamma`): from the program's fetches of the image and the S# words every dword
/// of which is a proven value; a sampler whose words are not known is not a force-degamma use.
#[test]
fn a_dispatch_flags_the_force_degamma_uses_of_an_image() {
    use crate::gpu::native_frame::images::Fetch;
    use rdna::analysis::{Prov, ResKind};
    let mut plan = Plan::default();
    let sampler = |dwords: Vec<Prov>| rdna::analysis::Resource {
        kind: ResKind::Sampler, dwords, written: false, read: false, formatted: false, atomic: false, table: None, extent: None,
        proven_extent: None, proven_index: 0, proven_voffset: 0, proven_soffset: 0, scalar: false,
    };
    // Resource 0 is no sampler; 1 holds the proven words of a force-degamma S#, 2 a clear one, 3 words that are not proven (a user dword).
    let known = |w: u32| Prov::Const(w);
    let mut image = sampler(vec![]);
    image.kind = ResKind::Image;
    plan.resources = vec![image, sampler(vec![known(1 << 20), known(0), known(0), known(0)]), sampler(vec![known(0); 4]), sampler(vec![Prov::User(2), known(0), known(0), known(0)])];
    let word = |p: &Prov| match p {
        Prov::Const(w) => Some(*w),
        _ => None,
    };
    let f = |fetches: &[Fetch]| dispatch_degamma(Some(&fetches.to_vec()), &plan, word);
    assert_eq!(f(&[Fetch::Sample(1)]), (true, false));
    assert_eq!(f(&[Fetch::Sample(1), Fetch::SampleLz(2)]), (true, true));
    assert_eq!(f(&[Fetch::Sample(2)]), (false, false));
    assert_eq!(f(&[Fetch::Sample(1), Fetch::Whole]), (true, true));
    assert_eq!(f(&[Fetch::Sample(3)]), (false, false), "a sampler whose words are not all known");
    assert_eq!(f(&[Fetch::Sample(0)]), (false, false), "a resource that is no sampler");
    assert_eq!(dispatch_degamma(None, &plan, word), (false, false));
    // Words that are not proven values: not known, so not a force-degamma use.
    assert_eq!(dispatch_degamma(Some(&vec![Fetch::Sample(1)]), &plan, |_| None), (false, false));
}

/// What a dispatch proves of the views one sampler samples (`sampler_uses`): none is a volume (T# type 10 or MIMG dim 2) -> `non_volume`;
/// the perf_mod of the T#s, only when the S# has a secondary LOD bias; a table's entries all count; nothing known proves nothing. The
/// must-change-nothing cases: a 3D T#, a 3D instruction, a T# the CPU does not hold, and no use at all prove nothing.
#[test]
fn a_dispatch_proves_non_volume_views_and_the_perf_mod_of_the_images_a_sampler_samples() {
    // Instruction at pc 0 reads image 0 through sampler 5; pc 2 reads image 1 through sampler 5; pc 4 reads image 2 through sampler 6.
    let mut plan = Plan::default();
    plan.inst_res.insert(0, (0, Some(5)));
    plan.inst_res.insert(2, (1, Some(5)));
    plan.inst_res.insert(4, (2, Some(6)));
    let image = |res: usize, t: [u32; 8]| Bound::Image { runtime_word: None, res, binding: 0, surface: bare_surface(), written: false, words: t };
    let table = |res: usize, ts: &[[u32; 8]]| Bound::Table {
        res,
        binding: 0,
        spec: ResSpec::Buffer { format: 0, dst_sel: 0 },
        entries: ts.iter().enumerate().map(|(k, t)| (k as u32, *t, bare_surface())).collect(),
        failed: Vec::new(),
        len: ts.len() as u32,
        classed: None,
    };
    let mimg: BTreeMap<usize, tr::MimgFacts> = [(0, mimg_dims(&[1])), (1, mimg_dims(&[1, 5])), (2, mimg_dims(&[2]))].into_iter().collect();
    let plain = [0u32, 0, 0, 0];
    let sec = [0u32, 0, 1 << 14, 0];
    let bound = vec![image(0, t_of(9, 7)), image(1, t_of(9, 7)), image(2, t_of(9, 3))];
    // Sampler 5: both images 2D, perf_mod 7 on both. Without a secondary bias the perf_mod is not asked for.
    assert_eq!(sampler_uses(&plan, &mimg, &[], &bound, 5, plain, |_| false), SampleUses { non_volume: true, ..Default::default() });
    assert_eq!(sampler_uses(&plan, &mimg, &[], &bound, 5, sec, |_| false), SampleUses { non_volume: true, perf_mod: Some(7), ..Default::default() });
    // Sampler 6: its image has a 3D instruction (dim 2): not a proof, though the T# is 2D; the perf_mod is its own.
    assert_eq!(sampler_uses(&plan, &mimg, &[], &bound, 6, sec, |_| false), SampleUses { non_volume: false, perf_mod: Some(3), ..Default::default() });
    // A 3D T# (type 10) on one of the images: no proof.
    let bound3 = vec![image(0, t_of(9, 7)), image(1, t_of(10, 7)), image(2, t_of(9, 3))];
    assert!(!sampler_uses(&plan, &mimg, &[], &bound3, 5, plain, |_| false).non_volume);
    // Two perf_mods: none known (a fixed layout holds one sampler object).
    let mixed = vec![image(0, t_of(9, 7)), image(1, t_of(9, 5)), image(2, t_of(9, 3))];
    assert_eq!(sampler_uses(&plan, &mimg, &[], &mixed, 5, sec, |_| false), SampleUses { non_volume: true, perf_mod: None, ..Default::default() });
    // An image the CPU does not hold (not bound: a T# a shader wrote): no proof, no perf_mod.
    let unbound = vec![image(0, t_of(9, 7))];
    assert_eq!(sampler_uses(&plan, &mimg, &[], &unbound, 5, sec, |_| false), SampleUses::default());
    // A sampler with no use at all proves nothing.
    assert_eq!(sampler_uses(&plan, &mimg, &[], &bound, 9, sec, |_| false), SampleUses::default());
    // An image table: every entry counts; an empty one proves nothing.
    let mut tplan = Plan::default();
    tplan.inst_res.insert(0, (0, Some(5)));
    let tmimg: BTreeMap<usize, tr::MimgFacts> = [(0, mimg_dims(&[1]))].into_iter().collect();
    assert_eq!(sampler_uses(&tplan, &tmimg, &[], &[table(0, &[t_of(9, 7), t_of(13, 7)])], 5, sec, |_| false), SampleUses { non_volume: true, perf_mod: Some(7), ..Default::default() });
    assert_eq!(sampler_uses(&tplan, &tmimg, &[], &[table(0, &[t_of(9, 7), t_of(10, 7)])], 5, sec, |_| false).non_volume, false);
    assert_eq!(sampler_uses(&tplan, &tmimg, &[], &[table(0, &[t_of(9, 7), t_of(9, 1)])], 5, sec, |_| false).perf_mod, None);
    assert_eq!(sampler_uses(&tplan, &tmimg, &[], &[table(0, &[])], 5, sec, |_| false), SampleUses::default());
    // An image whose instructions name no dimension proves nothing.
    assert!(!sampler_uses(&tplan, &BTreeMap::new(), &[], &[image(0, t_of(9, 7))], 5, plain, |_| false).non_volume);
}

#[test]
fn compare_probe_identifies_the_refused_table_entry_even_when_views_share_a_base() {
    let slots = slots(vec![row(2, 5, Some(SLOT))]);
    let pairs = [(0, 2)];
    let depth = surface(vk::Format::D32_SFLOAT, vk::ImageAspectFlags::DEPTH);
    let color = surface(vk::Format::R32_SFLOAT, vk::ImageAspectFlags::COLOR);
    let words = tsharp(9, 4);
    let mut device = Device { depth_formats: vec![depth.format], ..Default::default() };
    let bound = [
        image(1, words, color, false),
        Bound::Table { res: 0, binding: 3, spec: ResSpec::Buffer { format: 0, dst_sel: 0 },
            entries: vec![(1, words, depth), (7, words, color)], failed: vec![], len: 8, classed: None },
    ];
    let why = check_views(&pairs, &slots, &bound, &mut device).unwrap_err();
    let row = color_detail(&why, &pairs, &slots, &bound, &mut device).unwrap();
    assert!(row.contains("img=0 smp=2 entry=Some(7) view=R32_SFLOAT"), "{row}");
    assert_eq!(name_of(check_views(&pairs, &slots, &bound, &mut device)), Some(dref::COMPARE_ON_COLOR_FORMAT));
    let plain = [image(0, words, color, false)];
    assert!(color_detail(&why, &pairs, &slots, &plain, &mut device).unwrap().contains("entry=None"));
    device.depth_formats.push(color.format);
    assert!(check_views(&pairs, &slots, &bound, &mut device).is_ok());
    assert!(color_detail(&why, &pairs, &slots, &bound, &mut device).is_none());
}
