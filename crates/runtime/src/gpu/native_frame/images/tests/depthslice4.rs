use super::*;
use crate::gpu::native_frame::bindless::ViewInfo;
use crate::gpu::native_frame::issue::seam::fakes::{HoleList, NoteRecorder, OneRun};
use crate::gpu::native_frame::savefmt::{RegSeed, SavedDepthLayout};
use ash::vk::Handle;

const DEPTH: u64 = 0x1030_0000_00;
const STENCIL: u64 = 0x1030_8000_00;
const META: u64 = 0x1031_0000_00;

fn db(z: u32, stencil: bool, htile: bool, stencil_plain: bool) -> Regs {
    let mut r = Regs::new();
    set(&mut r, 0x2801C, (63 << 16) | 63);
    set(&mut r, 0x28040, z | (24 << 4) | (u32::from(htile) << 29));
    set(&mut r, 0x28044, u32::from(stencil) | (24 << 4) | (u32::from(stencil_plain) << 29));
    set(&mut r, 0x28ABC, 1 << 18);
    for (low, high, base) in [(0x28048, 0x28068, DEPTH), (0x2804C, 0x2806C, STENCIL), (0x28014, 0x28078, META)] {
        set(&mut r, low, (base >> 8) as u32);
        set(&mut r, high, (base >> 40) as u32);
    }
    r
}

fn attachment(r: &Regs) -> Result<(TargetSpec, DepthLayout), &'static str> {
    let t = depth_target_spec(r)?;
    let meta = t.compressed.then(|| htile_bind(r, &t));
    let stencil = t.stencil.then(|| stencil_bytes(&t, ctx_reg(r, 0x28044), t.stencil_base)).transpose()?;
    Ok((t, DepthLayout::for_target(&t, meta.as_ref(), stencil)?))
}

fn target_plan(t: TargetSpec, d: DepthLayout) -> Plan {
    let desc = target_desc(&t, true);
    Plan {
        base: t.base, format: t.format, width: t.width, height: t.height, layers: t.layers, levels: 1,
        sw_mode: t.sw_mode, cube: false, volume: false, depth: 1, made: Made::Depth,
        layout: NativeLayout::for_game(&desc), slice_extent: None,
        start_hole: t.compressed.then_some(name::TARGET_HTILE), stencil_hole: t.stencil,
        depth_layout: Some(d), stencil_plane: t.stencil.then_some((t.stencil_base, t.stencil_sw_mode)),
        view: None, dcc_saved: false, dcc_clear: None, skip_layers: 0, samples: t.samples, locations: false,
    }
}

fn retained(t: TargetSpec, proof: DepthLayout) -> Entry {
    let p = target_plan(t, proof);
    let mut e = refill::entry(t.base, p.layout.unwrap(), t.format, Made::Depth, 1, t.layers);
    (e.width, e.height, e.samples, e.aspect) = (t.width, t.height, t.samples, old::aspects(t.format));
    e.depth_layout = Some(proof);
    e.stencil = proof.stencil.map(|p| {
        let r = p.range();
        (r.base, r.len)
    });
    e.stencil_tiled = t.stencil_tiled;
    e.stencil_sw_mode = t.stencil_sw_mode;
    e
}

fn store_for(t: TargetSpec, proof: DepthLayout) -> NativeImages {
    let mut images = NativeImages::new();
    images.transfer_caps = Some(TransferCaps::default());
    images.surf_insert(t.base, retained(t, proof));
    if t.stencil {
        images.stencil_of.insert(t.stencil_base, t.base);
    }
    images
}

fn words(base: u64, format: u32, sw: u32) -> [u32; 8] {
    let components = 4 | (5 << 3) | (6 << 6) | (7 << 9);
    [
        (base >> 8) as u32, ((base >> 40) as u32 & 0xff) | (format << 20) | (3 << 30),
        15 | (63 << 14) | (1 << 31), components | (sw << 20) | (9 << 28), 0, 0, 0, 0,
    ]
}

fn empty() -> OneRun {
    OneRun { base: 0, bytes: Vec::new(), save_holes: Vec::new() }
}

#[test]
fn depthslice4_target_pair_swizzle_samples_and_extent_table() {
    for z in 0..4 {
        for s in [false, true] {
            let picked = depth_target_spec(&db(z, s, false, false)).map(|t| t.format);
            let expect = match (z, s) {
                (0, false) => Err(name::TARGET_UNBOUND),
                (1, false) => Ok(vk::Format::D16_UNORM),
                (2, false) => Err(name::TARGET_FORMAT),
                (3, false) => Ok(vk::Format::D32_SFLOAT),
                (3, true) => Ok(vk::Format::D32_SFLOAT_S8_UINT),
                _ => Err(name::TARGET_ZS_FORMAT),
            };
            assert_eq!(picked, expect);
        }
    }
    for log in 0..4 {
        for mode in 0..32 {
            for which in [DsPlane::Depth, DsPlane::Stencil] {
                let mut r = db(3, true, false, false);
                set(&mut r, 0x28040, 3 | (log << 2) | (if which == DsPlane::Depth { mode } else { 24 } << 4));
                set(&mut r, 0x28044, 1 | (if which == DsPlane::Stencil { mode } else { 24 } << 4));
                let t = depth_target_spec(&r).unwrap();
                assert_eq!(t.samples, 1 << log);
                let source = if which == DsPlane::Depth { target_desc(&t, true) } else { stencil_desc(&t) };
                let known = if log == 0 { NativeLayout::for_game(&source) } else { NativeLayout::for_game_msaa(&source, t.samples) };
                match known {
                    Ok(layout) => {
                        let proof = attachment(&r).unwrap().1.plane(which).unwrap();
                        assert_eq!(proof.range().len, layout.slice_size);
                    }
                    Err(why) => assert_eq!(attachment(&r), Err(why.name())),
                }
            }
        }
    }
    let mut r = db(1, false, false, false);
    set(&mut r, 0x28068, 0x101);
    set(&mut r, 0x28008, 0xc0ff_ffff);
    let (t, d) = attachment(&r).unwrap();
    assert_eq!((t.base, t.slice, t.layers), (DEPTH | 1 << 40, 8191, 8192));
    assert_eq!(d.depth.range().len, 8192 * d.depth.slice_stride());
    set(&mut r, 0x28008, 1);
    assert_eq!(attachment(&r), Err(name::TARGET_VIEW));
}

#[test]
fn depthslice4_target_rebind_d16_control_and_depth_only_htile() {
    let r = db(1, false, false, false);
    let (t, proof) = attachment(&r).unwrap();
    let mut images = store_for(t, proof);
    assert!(images.depth_planned(&r));
    let mut inactive = r.clone();
    set(&mut inactive, 0x28014, u32::MAX);
    set(&mut inactive, 0x28ABC, 0);
    assert!(images.depth_planned(&inactive));
    let htile = db(1, false, true, true);
    assert!(!images.depth_planned(&htile));
    let arena = empty();
    let mut rec = NoteRecorder::default();
    let mut holes = HoleList::default();
    assert_eq!(images.depth_target(&mut Io { arena: &arena, rec: &mut rec, holes: &mut holes }, &htile), Err(name::TARGET_DEPTH_STORAGE_CHANGED));
    assert!(rec.0.is_empty());
    assert!(images.depth_planned(&r));
    for enabled in [false, true] {
        for stencil_plain in [false, true] {
            let valid = db(3, true, enabled, stencil_plain);
            let (_, d) = attachment(&valid).unwrap();
            assert_eq!(d.depth.is_plain(), !enabled);
            assert_eq!(d.stencil.unwrap().is_plain(), !enabled || stencil_plain);
            let mut bad = valid.clone();
            set(&mut bad, 0x28ABC, 0);
            assert_eq!(attachment(&bad).is_ok(), !enabled);
            set(&mut bad, 0x28ABC, 1 << 18);
            let z = ctx_reg(&bad, 0x28040) | (1 << 2);
            set(&mut bad, 0x28040, z);
            if enabled {
                assert_eq!(attachment(&bad), Err(metaclear::name::EXTENT_UNPROVEN));
            }
        }
    }
    images.surfaces.clear();
}

#[test]
fn depthslice4_growth_checks_prefix_and_all_destination_ranges() {
    for (stencil, htile) in [(false, false), (true, false), (true, true)] {
        let (t, d) = attachment(&db(3, stencil, htile, false)).unwrap();
        let mut images = store_for(t, d);
        let bigger = images.preflight_growth(t.base, 3, false).unwrap().unwrap();
        assert_eq!(bigger.depth.range().len, 3 * d.depth.range().len);
        assert_eq!(bigger.stencil.map(|s| s.range().len), d.stencil.map(|s| 3 * s.range().len));
        assert_eq!(bigger.metadata().map(|m| m.len), d.metadata().map(|m| 3 * m.len));
        assert!(d.check_rebind(bigger).is_ok());
        assert_eq!(images.preflight_growth(t.base, 0, false), Err(name::TARGET_DEPTH_LAYOUT_CHANGED));
        images.surfaces.clear();
    }

    let (mut t, _) = attachment(&db(3, true, false, false)).unwrap();
    t.stencil_base = t.base + target_bytes(&t, true).unwrap().len;
    let s = stencil_bytes(&t, t.stencil_sw_mode << 4, t.stencil_base).unwrap();
    let d = DepthLayout::for_target(&t, None, Some(s)).unwrap();
    let mut images = store_for(t, d);
    let arena = empty();
    let mut rec = NoteRecorder::default();
    let mut holes = HoleList::default();
    assert_eq!(images.regrow(&mut Io { arena: &arena, rec: &mut rec, holes: &mut holes }, t.base, 2, false), Err(name::TARGET_STENCIL_LAYOUT_CHANGED));
    assert_eq!(images.surfaces[&t.base].depth_layout, Some(d));
    assert!(rec.0.is_empty());
    t.base = u64::MAX - 255;
    assert_eq!(DepthLayout::for_target(&t, None, Some(s)), Err(name::TARGET_DEPTH_LAYOUT_CHANGED));
    images.surfaces.clear();
}

#[test]
fn depthslice4_sampled_planes_match_addressing_independent_of_component_mapping() {
    let (t, d) = attachment(&db(3, true, false, false)).unwrap();
    let e = retained(t, d);
    for (which, base, format) in [(DsPlane::Depth, DEPTH, 22), (DsPlane::Stencil, STENCIL, 5)] {
        let mut good = words(base, format, 24);
        assert!(e.check_texture_plane(which, &texture_spec(&good).unwrap(), false).is_ok());
        good[3] ^= 1;
        assert!(e.check_texture_plane(which, &texture_spec(&good).unwrap(), false).is_ok());
        let bad = words(base, format, 27);
        assert_eq!(e.check_texture_plane(which, &texture_spec(&bad).unwrap(), false), Err(which.layout_error()));
    }
    let (t, proof) = attachment(&db(3, true, true, false)).unwrap();
    let compressed = retained(t, proof);
    let mut metadata = words(STENCIL, 5, 24);
    metadata[6] = DCC_ENABLE | DCC_PIPE_ALIGNED | (((META >> 8) & 0xff) as u32) << 24;
    metadata[7] = (META >> 16) as u32;
    assert!(compressed.check_texture_plane(DsPlane::Stencil, &texture_spec(&metadata).unwrap(), false).is_ok());
    metadata[7] ^= 1;
    assert_eq!(compressed.check_texture_plane(DsPlane::Stencil, &texture_spec(&metadata).unwrap(), false), Err(name::TARGET_STENCIL_STORAGE_CHANGED));
}

#[test]
fn depthslice4_bindless_checks_second_slot_before_consuming_the_first() {
    let (t, d) = attachment(&db(3, true, true, true)).unwrap();
    let mut im = store_for(t, d);
    im.surfaces.get_mut(&t.base).unwrap().note_stencil_fill(0x2f);
    im.refill.stencil.insert(STENCIL);
    let s = ViewInfo { base: DEPTH, image: vk::Image::null(), levels: (0, 1), layers: (0, 1), aspect: vk::ImageAspectFlags::STENCIL.as_raw() };
    let replaced = ViewInfo { image: vk::Image::from_raw(19), ..s };
    let arena = empty();
    let mut rec = NoteRecorder::default();
    let mut holes = HoleList::default();
    let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
    assert_eq!(im.refill_for_views(&mut io, &[s, replaced]), Err(name::TARGET_STENCIL_LAYOUT_CHANGED));
    assert!(im.refill.stencil.contains(&STENCIL));
    assert_eq!(im.refill_for_views(&mut io, &[s]), Ok(()));
    assert!(im.refill.stencil.is_empty());
    assert!(rec.0.is_empty());
    im.surfaces.clear();
}

#[test]
fn depthslice4_depth_refill_cannot_consume_a_mark_for_an_unproved_view() {
    let (t, d) = attachment(&db(1, false, false, false)).unwrap();
    let mut im = store_for(t, d);
    let r = d.depth.range();
    im.refill_mark(r);
    let arena = empty();
    let caps = TransferCaps::default();
    assert!(im.refill_plan(&arena, DEPTH, (0, 0), (0, 1), caps, &|| true).is_ok());
    assert_eq!(im.refill_plan(&arena, DEPTH, (0, 0), (0, 2), caps, &|| true).err(), Some(name::TARGET_DEPTH_LAYOUT_CHANGED));
    assert!(im.refill_will_serve(DEPTH));
    im.surfaces.clear();
}

struct Packed {
    records: Vec<(SavedTexels, SavedPlaneLayouts)>,
    rewrites: Vec<GuestRange>,
}

impl Arena for Packed {
    fn locate(&self, _: GuestRange) -> Result<BufRef, &'static str> { Err(hole::ARENA_GAP) }
    fn read(&self, _: GuestRange, _: &mut [u8]) -> Result<(), &'static str> { Err(hole::ARENA_GAP) }
    fn save_hole(&self, _: GuestRange) -> Option<&str> { None }
    fn gpu_written(&self, r: GuestRange) -> bool {
        self.rewrites.iter().any(|a| a.base < r.base + r.len && r.base < a.base + a.len)
    }
    fn gpu_plane_records<'a>(&'a self, base: u64, visit: &mut dyn FnMut(&'a SavedTexels, SavedPlaneLayouts)) {
        for (record, proof) in self.records.iter().filter(|(r, _)| r.base == base) {
            visit(record, *proof);
        }
    }
}

fn packed(base: u64, f: vk::Format, texel: &[u8], layers: u32) -> SavedTexels {
    SavedTexels {
        base, vkformat: f.as_raw(), width: 64, height: 64, layers, depth: 1, levels: 1,
        data: texel.repeat(64 * 64 * layers as usize),
    }
}

#[test]
fn depthslice4_saved_depth_selection_fallback_ambiguity_and_restricted_range() {
    let (t, d) = attachment(&db(3, false, false, false)).unwrap();
    let mut p = target_plan(t, d);
    let record = packed(DEPTH, vk::Format::R32_SFLOAT, &0.5f32.to_le_bytes(), 2);
    let proof = SavedDepthLayout { sw_mode: 24, bytes: 2 * d.depth.range().len, linear_pitch: None, htile: None };
    let exact = SavedPlaneLayouts { depth: Some(proof), stencil: None };
    let wrong = SavedPlaneLayouts { depth: Some(SavedDepthLayout { sw_mode: 27, ..proof }), stencil: None };
    let mut a = Packed { records: vec![(record.clone(), wrong), (record.clone(), exact)], rewrites: Vec::new() };
    let range = TransferCaps::default;
    let pick = depth_layout::select_saved_plane;
    assert!(std::ptr::eq(pick(&a, &p, DsPlane::Depth, &range, None).unwrap().unwrap(), &a.records[1].0));
    a.records.reverse();
    assert!(std::ptr::eq(pick(&a, &p, DsPlane::Depth, &range, None).unwrap().unwrap(), &a.records[0].0));

    let (mut names, mut staging, mut regions) = (BTreeSet::new(), Vec::new(), Vec::new());
    let layout = p.layout.as_ref().unwrap().clone();
    let (done, mips) = first_depth_upload(&p, &layout, &a, None, None, false, range(), &mut names, &mut staging, &mut regions).unwrap();
    assert_eq!((done.len(), mips, regions.len()), (1, Some((0, 0)), 1));
    a.records.push((record.clone(), exact));
    assert!(pick(&a, &p, DsPlane::Depth, &range, None).unwrap().is_some());
    a.records[2].0.data[0] ^= 1;
    assert_eq!(pick(&a, &p, DsPlane::Depth, &range, None), Err(name::TARGET_DEPTH_LAYOUT_CHANGED));
    a.records = vec![(record.clone(), SavedPlaneLayouts::default())];
    assert_eq!(pick(&a, &p, DsPlane::Depth, &range, None), Err(name::TARGET_DEPTH_LAYOUT_CHANGED));
    a.records = vec![(packed(DEPTH, vk::Format::R32_SFLOAT, &2.0f32.to_le_bytes(), 2), exact)];
    assert_eq!(pick(&a, &p, DsPlane::Depth, &range, None), Err(IMAGE_REFILL_DEPTH_RANGE));
    assert!(pick(&a, &p, DsPlane::Depth, &|| TransferCaps::of_device(true), None).unwrap().is_some());

    p.depth_layout = Some(d.resized(2).unwrap());
    p.layers = 2;
    p.skip_layers = 1;
    a.records = vec![(record, exact)];
    a.rewrites.push(d.depth.range());
    assert!(pick(&a, &p, DsPlane::Depth, &range, None).unwrap().is_some());
    a.rewrites.push(GuestRange { base: DEPTH + d.depth.range().len, len: 1 });
    assert_eq!(pick(&a, &p, DsPlane::Depth, &range, None), Ok(None));
}

#[test]
fn depthslice4_saved_stencil_is_linked_to_its_record_and_corroborated_by_present_db_words() {
    let r = db(3, true, true, false);
    let (t, d) = attachment(&r).unwrap();
    let p = target_plan(t, d);
    let texels = packed(STENCIL, vk::Format::R8_UINT, &[73], 1);
    let meta = d.metadata().unwrap();
    let layout = SavedStencilLayout {
        sw_mode: 24, bytes: d.stencil.unwrap().range().len,
        htile: Some(SavedStencilHtile { base: meta.base, bytes: meta.len, depth_sw_mode: 24, pipe_aligned: true }),
    };
    let seed = RegSeed { ctx: r.ctx.clone(), ..Default::default() };
    let derived = depth_layout::stencil_from_saved_db(&seed, &texels, layout).unwrap();
    let a = Packed { records: vec![(texels.clone(), SavedPlaneLayouts { depth: None, stencil: Some(derived) })], rewrites: Vec::new() };
    assert!(depth_layout::select_saved_plane(&a, &p, DsPlane::Stencil, &TransferCaps::default, None).unwrap().is_some());
    let truncated = RegSeed { ctx: seed.ctx[..10].to_vec(), ..Default::default() };
    assert_eq!(depth_layout::stencil_from_saved_db(&truncated, &texels, layout), None);

    // A hold records the same DB words after either producer history. Without
    // the link, equal packed contents cannot distinguish the two swizzles.
    for original_swizzle in [24, 27] {
        let mut producer = r.clone();
        set(&mut producer, 0x28044, 1 | (original_swizzle << 4));
        assert_eq!(attachment(&producer).unwrap().1.stencil.unwrap().range(), d.stencil.unwrap().range());
        let legacy = Packed { records: vec![(texels.clone(), SavedPlaneLayouts::default())], rewrites: Vec::new() };
        assert_eq!(depth_layout::select_saved_plane(&legacy, &p, DsPlane::Stencil, &TransferCaps::default, None), Err(name::TARGET_STENCIL_LAYOUT_CHANGED));
    }
}

#[test]
fn depthslice4_plane_handoff_matches_the_written_layout_and_the_destination() {
    let (t, d) = attachment(&db(1, false, false, false)).unwrap();
    let tex = texture_spec(&words(DEPTH, 7, 24)).unwrap();
    let mut source = refill::entry(DEPTH, tex.layout.unwrap(), vk::Format::R16_UNORM, Made::Texture, 1, 1);
    (source.width, source.height, source.native_made) = (64, 64, true);
    let mut im = NativeImages::new();
    im.transfer_caps = Some(TransferCaps::default());
    im.surf_insert(DEPTH, source);
    assert_eq!(im.preflight_imports(&t, d), Ok(()));
    im.surfaces.get_mut(&DEPTH).unwrap().slice = Some(d.depth.slice_stride() / 2);
    assert_eq!(im.preflight_imports(&t, d), Err(name::TARGET_DEPTH_LAYOUT_CHANGED));
    im.surfaces.clear();
}

#[test]
fn depthslice4_predraw_snapshot_requires_the_whole_proved_source() {
    let (t, d) = attachment(&db(3, false, false, false)).unwrap();
    let mut im = store_for(t, d);
    let s = texture_spec(&words(DEPTH, 22, 24)).unwrap();
    let arena = empty();
    assert!(im.preflight_side_plane(&arena, &s).is_ok());
    let wrong = texture_spec(&words(DEPTH, 22, 27)).unwrap();
    assert_eq!(im.preflight_side_plane(&arena, &wrong).err(), Some(name::TARGET_DEPTH_LAYOUT_CHANGED));
    let mut bigger = s.clone();
    bigger.layers = 2;
    bigger.desc.slices = 2;
    assert_eq!(im.preflight_side_plane(&arena, &bigger).err(), Some(name::TARGET_DEPTH_LAYOUT_CHANGED));
    assert!(im.stand.side.is_empty());
    im.surfaces.clear();
}

#[test]
fn depthslice4_stencil_clear_checks_only_its_own_plain_proved_plane() {
    let (t, p) = attachment(&db(3, true, true, true)).unwrap();
    let e = retained(t, p);
    assert!(e.stencil_clear_proved());
    let (t, p) = attachment(&db(3, true, true, false)).unwrap();
    assert!(!retained(t, p).stencil_clear_proved());
    let mut missing = retained(t, p);
    missing.depth_layout = None;
    assert!(!missing.stencil_clear_proved());
}

#[test]
fn depthslice4_device_features_and_malformed_saved_layouts() {
    let depth = vk::Format::D16_UNORM;
    for supported in [true, false] {
        let mut im = NativeImages::new();
        im.compare_formats.insert(depth, supported);
        assert_eq!(im.depth_compare_format(depth), supported);
        let counts = |_: vk::ImageUsageFlags, _: vk::ImageCreateFlags| {
            if supported { vk::SampleCountFlags::TYPE_4 } else { vk::SampleCountFlags::TYPE_1 }
        };
        assert_eq!(msaaimg::shape(4, true, true, false, false, false, counts).map(|_| ()),
            if supported { Ok(()) } else { Err(name::IMAGE_DEPTH_LOCATIONS) });
    }
    for invalid in [
        "depth_layout=32,4096,-",
        "depth_layout=24,0,-",
        "depth_layout=0,4096,-",
        "depth_layout=24,4096,64",
        "depth_layout=24,4096,- depth_layout=24,4096,-",
    ] {
        assert!(savefmt::parse_saved_depth(invalid).is_err());
    }
    assert!(savefmt::parse_saved_depth("unrelated=old").unwrap().is_none());
    assert!(savefmt::parse_saved_depth("depth_layout=24,4096,-").unwrap().is_some());
}

#[test]
fn depthslice4_auxiliary_buffers_and_neighboring_ranges() {
    let (t, d) = attachment(&db(3, true, true, false)).unwrap();
    let mut im = store_for(t, d);
    let arena = empty();
    let meta = GuestRange { base: META + 2, len: 1 };
    let stencil = GuestRange { base: STENCIL + 2, len: 1 };
    let neighbor = GuestRange { base: META + d.metadata().unwrap().len, len: 1 };
    assert_eq!(im.guest_sync_refusal_of(&arena, meta), Some(name::IMAGE_GUEST_BYTES_COMPRESSED));
    assert_eq!(im.guest_sync_refusal_of(&arena, stencil), Some(name::IMAGE_GUEST_DEPTH_UNSERVED));
    assert_eq!(im.guest_sync_refusal_of(&arena, neighbor), None);
    im.mark_depth_cover(DEPTH, (0, 1), vk::ImageAspectFlags::STENCIL, Must::Nothing);
    assert!(!im.ledger.latest_layer.contains_key(&(DEPTH, 0)));
    assert_eq!(im.surfaces[&DEPTH].cells_meeting(&[(meta.base, meta.base + meta.len)]).unwrap(), BTreeSet::from([(0, 0)]));
    im.refill_mark(neighbor);
    assert!(!im.refill_will_serve(DEPTH));
    im.refill_mark(meta);
    assert!(im.refill_will_serve(DEPTH));
    im.surfaces.clear();
}
