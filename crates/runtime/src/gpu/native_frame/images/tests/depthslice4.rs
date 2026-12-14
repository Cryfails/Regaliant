use super::*;
use crate::gpu::native_frame::bindless::ViewInfo;
use crate::gpu::native_frame::issue::seam::fakes::{HoleList, NoteRecorder, OneRun};
use crate::gpu::native_frame::savefmt::{RegSeed, SavedDbProducer, SavedDepthLayout};
use ash::vk::Handle;

pub(super) const DEPTH: u64 = 0x1030_0000_00;
const STENCIL: u64 = 0x1030_8000_00;
const META: u64 = 0x1031_0000_00;

pub(super) fn db(z: u32, stencil: bool, htile: bool, stencil_plain: bool) -> Regs {
    let mut r = Regs::new();
    set(&mut r, 0x2801C, (63 << 16) | 63);
    set(&mut r, 0x28040, z | (24 << 4) | (u32::from(htile) << 29));
    set(&mut r, 0x28044, u32::from(stencil) | (24 << 4) | (u32::from(stencil_plain) << 29));
    set(&mut r, 0x28ABC, 1 << 18);
    for (low, high, base) in [
        (0x28048, 0x28068, DEPTH), (0x28050, 0x28070, DEPTH),
        (0x2804C, 0x2806C, STENCIL), (0x28054, 0x28074, STENCIL),
        (0x28014, 0x28078, META),
    ] {
        set(&mut r, low, (base >> 8) as u32);
        set(&mut r, high, (base >> 40) as u32);
    }
    r
}

pub(super) fn attachment(r: &Regs) -> Result<(TargetSpec, DepthLayout), &'static str> {
    let t = depth_target_spec(r)?;
    let meta = t.compressed.then(|| htile_bind(r, &t));
    let stencil = t.stencil.then(|| stencil_bytes(&t, ctx_reg(r, 0x28044), t.stencil_base)).transpose()?;
    Ok((t, DepthLayout::for_target(&t, meta.as_ref(), stencil)?))
}

fn target_plan(t: TargetSpec, d: DepthLayout) -> Plan {
    let desc = target_desc(&t, true).unwrap();
    Plan {
        base: t.base, format: t.format, width: t.width, height: t.height, layers: t.layers, levels: 1,
        sw_mode: t.sw_mode, cube: false, volume: false, depth: 1, made: Made::Depth,
        layout: if t.samples == 1 { NativeLayout::for_game(&desc) } else { NativeLayout::for_game_msaa(&desc, t.samples) },
        slice_extent: None,
        start_hole: t.compressed.then_some(name::TARGET_HTILE), stencil_hole: t.stencil,
        depth_layout: Some(d), stencil_plane: t.stencil.then_some((t.stencil_base, t.stencil_sw_mode)),
        view: None, dcc_saved: false, dcc_clear: None, skip_layers: 0, samples: t.samples, locations: false,
    }
}

fn retained(t: TargetSpec, proof: DepthLayout) -> Entry {
    let p = target_plan(t, proof);
    let mut e = refill::entry(t.base, p.layout.unwrap(), t.format, Made::Depth, 1, t.layers);
    (e.width, e.height, e.samples, e.aspect) = (t.width, t.height, t.samples, vkformat::image_aspects(t.format));
    e.depth_layout = Some(proof);
    e.stencil = proof.stencil.map(|p| {
        let r = p.range();
        (r.base, r.len)
    });
    e.stencil_tiled = t.stencil_tiled;
    e.stencil_sw_mode = t.stencil_sw_mode;
    e
}

pub(super) fn store_for(t: TargetSpec, proof: DepthLayout) -> NativeImages {
    let mut images = NativeImages::new();
    images.refills.transfer_caps = Some(TransferCaps::default());
    images.surf_insert(t.base, retained(t, proof));
    if t.stencil {
        images.depth_bindings.stencil_of.insert(t.stencil_base, t.base);
    }
    images
}

pub(super) fn words(base: u64, format: u32, sw: u32) -> [u32; 8] {
    let components = 4 | (5 << 3) | (6 << 6) | (7 << 9);
    [
        (base >> 8) as u32, ((base >> 40) as u32 & 0xff) | (format << 20) | (3 << 30),
        15 | (63 << 14) | (1 << 31), components | (sw << 20) | (9 << 28), 0, 0, 0, 0,
    ]
}

pub(super) fn empty() -> OneRun {
    OneRun { base: 0, bytes: Vec::new(), save_holes: Vec::new() }
}

#[test]
fn depthslice4_target_pair_swizzle_samples_and_extent_table() {
    for z in 0..4 {
        for s in [false, true] {
            // A parallel Vulkan test can initialize a device without D16+S8. The exact
            // storage table describes an adapter that exposes every listed format.
            let regs = db(z, s, false, false);
            let picked = depth_formats::with_made_up_offer(depth_formats::DepthOffer::ALL, || {
                depth_target_spec(&regs).map(|t| t.format)
            });
            let expect = match (z, s) {
                (0, false) => Err(name::TARGET_UNBOUND),
                (1, false) => Ok(vk::Format::D16_UNORM),
                (2, false) => Ok(vk::Format::X8_D24_UNORM_PACK32),
                (1, true) => Ok(vk::Format::D16_UNORM_S8_UINT),
                (2, true) => Ok(vk::Format::D24_UNORM_S8_UINT),
                (3, false) => Ok(vk::Format::D32_SFLOAT),
                (3, true) => Ok(vk::Format::D32_SFLOAT_S8_UINT),
                (0, true) => Ok(vk::Format::S8_UINT),
                _ => Err(name::TARGET_ZS_FORMAT),
            };
            assert_eq!(picked, expect);
            // The source representation must stay identical on the process's actual device.
            assert_eq!(depth_target_spec(&regs).map(|t| t.guest_format()), expect);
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
                let source = if which == DsPlane::Depth { target_desc(&t, true).unwrap() } else { stencil_desc(&t) };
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
    assert_eq!(d.dz().range().len, 8192 * d.dz().slice_stride());
    set(&mut r, 0x28008, 1);
    assert_eq!(attachment(&r), Err(name::TARGET_VIEW));
}

#[test]
fn depthslice4_target_pair_uses_wider_storage_only_when_required() {
    use depth_formats::{with_made_up_offer, DepthConv, DepthOffer};
    let regs = db(1, true, false, false);
    for (d16_s8, held, conv) in [
        (false, vk::Format::D32_SFLOAT_S8_UINT, DepthConv::Unorm16InF32),
        (true, vk::Format::D16_UNORM_S8_UINT, DepthConv::Exact),
    ] {
        let offer = DepthOffer { d16_s8, ..DepthOffer::ALL };
        let t = with_made_up_offer(offer, || depth_target_spec(&regs)).unwrap();
        assert_eq!((t.guest_format(), t.format, t.conv), (vk::Format::D16_UNORM_S8_UINT, held, conv));
        assert!(t.stencil && t.has_depth());
    }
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
            assert_eq!(d.dz().is_plain(), !enabled);
            assert_eq!(d.stencil.unwrap().is_plain(), !enabled || stencil_plain);
            let mut bad = valid.clone();
            set(&mut bad, 0x28ABC, 0);
            assert_eq!(attachment(&bad).is_ok(), !enabled);
            // AddrLib uses the same HTILE extent for every DB sample count.
            for log in 1..=3 {
                let mut msaa = valid.clone();
                set(&mut msaa, 0x28040, ctx_reg(&valid, 0x28040) | (log << 2));
                let (t, msaa) = attachment(&msaa).unwrap();
                assert_eq!(t.samples, 1 << log);
                assert_eq!(msaa.htile_range(), d.htile_range());
            }
        }
    }
    images.active.surfaces.clear();
}

#[test]
fn depthslice4_msaa_htile_clear_requires_layout_before_claiming_the_fill() {
    for log in 1..=3 {
        for stencil_plain in [false, true] {
            let mut regs = db(3, true, true, stencil_plain);
            let zinfo = ctx_reg(&regs, 0x28040);
            set(&mut regs, 0x28040, zinfo | (log << 2));
            set(&mut regs, 0x28008, 1 | (1 << 13));
            set(&mut regs, 0x2802C, 0.375f32.to_bits());
            set(&mut regs, 0x28028, 0x5a);
            let (t, proof) = attachment(&regs).unwrap();
            let meta = htile_bind(&regs, &t);
            let stride = meta.size.unwrap() / u64::from(t.layers);
            let mut images = store_for(t, proof);
            let e = images.active.surfaces.get_mut(&t.base).unwrap();
            e.depth_contents = DepthContents::initial(&target_plan(t, proof), true, true);
            let held_stencil = e.stencil;
            images.refills.meta.add(meta.base + stride, meta.base + 2 * stride, metaclear::htile_word(0.375, !stencil_plain));
            let (fill, slices, value) = meta.depth_clear(&images.refills.meta, &t, 2).unwrap();
            assert_eq!(slices, (1, 1));
            assert_eq!(value.stencil, (!stencil_plain).then_some(0x5a));
            let make_job = || DepthClearJob { image: vk::Image::null(), target: t, meta, fill, slices, value };

            if !stencil_plain {
                images.active.surfaces.get_mut(&t.base).unwrap().stencil = None;
                assert!(matches!(images.claim_depth_clear(&make_job()), Err(name::TARGET_STENCIL_LAYOUT_CHANGED)));
                assert_eq!(images.refills.meta.len(), 1);
                images.active.surfaces.get_mut(&t.base).unwrap().stencil = held_stencil;
            }

            assert!(images.claim_depth_clear(&make_job()).is_ok());
            assert!(images.refills.meta.is_empty());
            images.finish_depth_clear(make_job());
            let contents = images.active.surfaces[&t.base].depth_contents.as_ref().unwrap();
            assert!(!contents.missing(DsPlane::Depth, (1, 1)));
            assert_eq!(contents.missing(DsPlane::Stencil, (1, 1)), stencil_plain);
            assert!(contents.missing(DsPlane::Depth, (0, 1)));
            assert!(contents.missing(DsPlane::Stencil, (0, 1)));
            images.active.surfaces.clear();
        }
    }
}

#[test]
fn htile_growth_compares_only_untouched_layers_and_never_picks_a_conflict() {
    let mut regs = db(3, false, true, true);
    set(&mut regs, 0x28008, 2 | (2 << 13));
    let (t, proof) = attachment(&regs).unwrap();
    let mut plan = target_plan(t, proof);
    plan.skip_layers = 1;
    let plane = proof.plane(DsPlane::Depth).unwrap();
    let meta = |layer| plane.htile_layers((layer, 1)).unwrap();
    let saved = packed(DEPTH, vk::Format::R32_SFLOAT, &0.5f32.to_le_bytes(), 3);
    let mut other = saved.clone();
    other.data[64 * 64 * 4] ^= 1;
    let legacy = SavedPlaneLayouts { allow_consumer_layout: true, ..Default::default() };
    let mut arena = Packed { records: vec![(saved, legacy), (other, legacy)], rewrites: vec![meta(0)] };
    let choose = |a: &Packed, layer| depth_layout::select_saved_range(a, &plan, DsPlane::Depth,
        &TransferCaps::default, None, Some(layer)).map(|s| s.is_some());
    for _ in 0..2 {
        assert_eq!(choose(&arena, 0), Ok(false));
        // Two fitting records that disagree on layer 1: no pick is proven, so none is made (the image is made from memory, counted
        // unproven by the start-hole route; owner G487), not a refusal.
        assert_eq!(choose(&arena, 1), Ok(false));
        assert_eq!(choose(&arena, 2), Ok(true));
        arena.records.reverse();
    }
    for r in [meta(2), plane.layer_range(2).unwrap()] {
        arena.rewrites.push(r);
        assert_eq!(choose(&arena, 2), Ok(false));
        arena.rewrites.pop();
    }
}

#[test]
fn depthslice4_growth_checks_prefix_and_all_destination_ranges() {
    let rec = NoteRecorder::default();
    for (stencil, htile) in [(false, false), (true, false), (true, true)] {
        let (t, d) = attachment(&db(3, stencil, htile, false)).unwrap();
        let mut images = store_for(t, d);
        let bigger = images.preflight_growth(t.base, 3, false, &rec).unwrap().unwrap();
        assert_eq!(bigger.dz().range().len, 3 * d.dz().range().len);
        assert_eq!(bigger.stencil.map(|s| s.range().len), d.stencil.map(|s| 3 * s.range().len));
        assert_eq!(bigger.htile_range().map(|m| m.len), d.htile_range().map(|m| 3 * m.len));
        assert!(d.check_rebind(bigger).is_ok());
        assert_eq!(images.preflight_growth(t.base, 0, false, &rec), Err(name::TARGET_DEPTH_LAYOUT_CHANGED));
        images.active.surfaces.clear();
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
    assert_eq!(images.active.surfaces[&t.base].depth_layout, Some(d));
    assert!(rec.0.is_empty());
    t.base = u64::MAX - 255;
    assert_eq!(DepthLayout::for_target(&t, None, Some(s)), Err(name::TARGET_DEPTH_LAYOUT_CHANGED));
    images.active.surfaces.clear();

    use crate::gpu::native_frame::msaa;
    for log in 1..=3 {
        let mut regs = db(3, true, false, false);
        let zinfo = ctx_reg(&regs, 0x28040);
        set(&mut regs, 0x28040, zinfo | (log << 2));
        let (t, d) = attachment(&regs).unwrap();
        let mut images = store_for(t, d);
        assert!(images.preflight_growth(t.base, 2, false, &rec).is_ok());
        assert_eq!(images.preflight_growth(t.base, 2, true, &rec), Err(name::IMAGE_DEPTH_LOCATIONS));
        let pattern = msaa::depth_pattern(t.samples, &msaa::Locations::Standard).unwrap();
        images.depth_bindings.depth_pattern = Some((pattern, true));
        assert!(images.preflight_growth(t.base, 2, true, &rec).is_ok());
        images.active.surfaces.get_mut(&t.base).unwrap().locations = true;
        assert_eq!(images.preflight_growth(t.base, 2, false, &rec), Err(name::IMAGE_DEPTH_LOCATIONS));
        assert!(rec.0.is_empty());
        images.active.surfaces.clear();
    }
}

#[test]
fn depthslice_bind_classifies_native_depth_and_stencil_formats() {
    use vk::Format as F;
    for (z, stencil, format, id, wrong_id) in [
        (1, false, F::D16_UNORM, 7, 22),
        (3, false, F::D32_SFLOAT, 22, 7),
        (3, true, F::D32_SFLOAT_S8_UINT, 22, 7),
    ] {
        let (t, proof) = attachment(&db(z, stencil, false, false)).unwrap();
        assert_eq!(t.format, format);
        let e = retained(t, proof);
        let sample = |base, id| texture_spec(&words(base, id, 24)).unwrap();
        assert!(e.check_texture_plane(DsPlane::Depth, &sample(DEPTH, id), false).is_ok());
        assert_eq!(e.check_texture_plane(DsPlane::Depth, &sample(DEPTH, wrong_id), false), Err(name::SURFACE_ALIAS));
        if stencil {
            let read = sample(STENCIL, 5);
            assert_eq!(read.format, F::R8_UINT);
            assert!(e.check_texture_plane(DsPlane::Stencil, &read, false).is_ok());
            assert_eq!(e.check_texture_plane(DsPlane::Stencil, &read, true), Err(name::SURFACE_ALIAS));
            assert_eq!(e.check_texture_plane(DsPlane::Stencil, &sample(STENCIL, 1), false), Err(name::SURFACE_ALIAS));
        }
    }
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
        // A depth plane's view refusal is named by the field (`PlaneLayout::view_field`): the swizzle mode is the slice description.
        let want = if which == DsPlane::Depth { name::TEXTURE_DEPTH_VIEW_DESC } else { which.layout_error() };
        assert_eq!(e.check_texture_plane(which, &texture_spec(&bad).unwrap(), false), Err(want));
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
    im.active.surfaces.get_mut(&t.base).unwrap().note_stencil_fill(0x2f);
    im.refills.refill.stencil.insert(STENCIL);
    let s = ViewInfo { base: DEPTH, image: vk::Image::null(), levels: (0, 1), layers: (0, 1), aspect: vk::ImageAspectFlags::STENCIL.as_raw(), volume: false };
    let replaced = ViewInfo { image: vk::Image::from_raw(19), ..s };
    let arena = empty();
    let mut rec = NoteRecorder::default();
    let mut holes = HoleList::default();
    let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
    assert_eq!(im.refill_for_views(&mut io, &[s, replaced]), Err(name::TARGET_STENCIL_LAYOUT_CHANGED));
    assert!(im.refills.refill.stencil.contains(&STENCIL));
    assert_eq!(im.refill_for_views(&mut io, &[s]), Ok(()));
    assert!(im.refills.refill.stencil.is_empty());
    assert!(rec.0.is_empty());
    im.active.surfaces.clear();
}

#[test]
fn depthslice4_depth_refill_cannot_consume_a_mark_for_an_unproved_view() {
    let (t, d) = attachment(&db(1, false, false, false)).unwrap();
    let mut im = store_for(t, d);
    let r = d.dz().range();
    im.refill_mark(r);
    let arena = empty();
    let caps = TransferCaps::default();
    assert!(im.refill_plan(&arena, DEPTH, (0, 0), (0, 1), caps, &|| true).is_ok());
    assert_eq!(im.refill_plan(&arena, DEPTH, (0, 0), (0, 2), caps, &|| true).err(), Some(name::TARGET_DEPTH_LAYOUT_CHANGED));
    assert!(im.refill_will_serve(DEPTH));
    im.active.surfaces.clear();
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
fn htile_growth_restores_gap_only_on_unproven_layers() {
    let mut regs = db(3, false, true, true);
    set(&mut regs, 0x28008, 2 | (2 << 13));
    set(&mut regs, 0x2802C, 0.375f32.to_bits());
    let (t, proof) = attachment(&regs).unwrap();
    let meta = htile_bind(&regs, &t);
    let stride = meta.size.unwrap() / u64::from(t.layers);
    let mut plan = target_plan(t, proof);
    plan.skip_layers = 1;
    for global in [false, true] {
        let mut images = NativeImages::new();
        images.refills.transfer_caps = Some(TransferCaps::default());
        let mut entry = retained(t, proof);
        entry.depth_contents = DepthContents::initial(&plan, true, false);
        entry.pending = vec![name::TARGET_HTILE.into()];
        if global { entry.pending.push(hole::ARENA_GAP.into()); }
        images.refills.meta.add(meta.base + 2 * stride, meta.base + 3 * stride, metaclear::htile_word(0.375, false));
        let arena = Packed { records: Vec::new(), rewrites: Vec::new() };
        let mut rec = NoteRecorder::default();
        let mut holes = HoleList::default();
        images.restore_single_sample_htile(&mut Io { arena: &arena, rec: &mut rec, holes: &mut holes }, &plan, &mut entry);
        assert!(entry.pending.iter().any(|n| n == hole::ARENA_GAP));
        images.surf_insert(t.base, entry);
        assert!(!images.depth_start_holes(t.base, (2, 1), false).is_empty());
        let (fill, slices, value) = meta.depth_clear(&images.refills.meta, &t, 3).unwrap();
        assert_eq!(slices, (2, 1));
        let job = DepthClearJob { image: vk::Image::null(), target: t, meta, fill, slices, value };
        images.claim_depth_clear(&job).unwrap();
        images.finish_depth_clear(job);
        assert_eq!(images.depth_start_holes(t.base, (2, 1), false).is_empty(), !global);
        for layers in [(1, 1), (1, 2)] {
            assert!(images.depth_start_holes(t.base, layers, false).iter().any(|h| h.name == hole::ARENA_GAP));
        }
        images.active.surfaces.clear();
    }
}

#[test]
fn depthslice4_saved_depth_selection_fallback_ambiguity_and_restricted_range() {
    let (t, d) = attachment(&db(3, false, false, false)).unwrap();
    let mut p = target_plan(t, d);
    let record = packed(DEPTH, vk::Format::R32_SFLOAT, &0.5f32.to_le_bytes(), 2);
    let proof = SavedDepthLayout { sw_mode: 24, bytes: 2 * d.dz().range().len, linear_pitch: None, htile: None };
    let exact = SavedPlaneLayouts { depth: Some(proof), ..Default::default() };
    let wrong = SavedPlaneLayouts { depth: Some(SavedDepthLayout { sw_mode: 27, ..proof }), ..Default::default() };
    let mut a = Packed { records: vec![(record.clone(), wrong), (record.clone(), exact)], rewrites: Vec::new() };
    let range = TransferCaps::default;
    let pick = depth_layout::select_saved_plane;
    assert!(std::ptr::eq(pick(&a, &p, DsPlane::Depth, &range, None).unwrap().unwrap().texels, &a.records[1].0));
    a.records.reverse();
    assert!(std::ptr::eq(pick(&a, &p, DsPlane::Depth, &range, None).unwrap().unwrap().texels, &a.records[0].0));

    let (mut names, mut staging, mut regions) = (BTreeSet::new(), Vec::new(), Vec::new());
    let layout = p.layout.as_ref().unwrap().clone();
    let (done, mips) = first_depth_upload(&p, &layout, &a, None, &mut None, false, range(), &mut names, &mut staging, &mut regions).unwrap();
    assert_eq!((done.len(), mips, regions.len()), (1, Some((0, 0)), 1));
    a.records.push((record.clone(), exact));
    assert!(pick(&a, &p, DsPlane::Depth, &range, None).unwrap().is_some());
    a.records[2].0.data[0] ^= 1;
    // RX (G487): two fitting records that disagree prove no pick; none is made and the start-hole route makes the image from memory.
    assert_eq!(pick(&a, &p, DsPlane::Depth, &range, None), Ok(None));
    a.records = vec![(record.clone(), SavedPlaneLayouts::default())];
    assert_eq!(pick(&a, &p, DsPlane::Depth, &range, None), Err(name::SAVED_DEPTH_PRODUCER_UNIDENTIFIED));
    a.records = vec![(packed(DEPTH, vk::Format::R32_SFLOAT, &2.0f32.to_le_bytes(), 2), exact)];
    assert_eq!(pick(&a, &p, DsPlane::Depth, &range, None), Err(IMAGE_REFILL_DEPTH_RANGE));
    assert!(pick(&a, &p, DsPlane::Depth, &|| TransferCaps::of_device(true), None).unwrap().is_some());

    p.depth_layout = Some(d.resized(2).unwrap());
    p.layers = 2;
    p.skip_layers = 1;
    a.records = vec![(record, exact)];
    a.rewrites.push(d.dz().range());
    assert!(pick(&a, &p, DsPlane::Depth, &range, None).unwrap().is_some());
    a.rewrites.push(GuestRange { base: DEPTH + d.dz().range().len, len: 1 });
    assert_eq!(pick(&a, &p, DsPlane::Depth, &range, None), Ok(None));
}

#[test]
fn depthslice4_saved_stencil_is_linked_to_its_record_and_corroborated_by_present_db_words() {
    let r = db(3, true, true, false);
    let (t, d) = attachment(&r).unwrap();
    let p = target_plan(t, d);
    let texels = packed(STENCIL, vk::Format::R8_UINT, &[73], 1);
    let meta = d.htile_range().unwrap();
    let layout = SavedStencilLayout {
        sw_mode: 24, bytes: d.stencil.unwrap().range().len,
        htile: Some(SavedStencilHtile { base: meta.base, bytes: meta.len, depth_sw_mode: 24, pipe_aligned: true }),
    };
    let seed = RegSeed { ctx: r.ctx.clone(), ..Default::default() };
    let derived = depth_layout::saved_db_evidence(
        depth_layout::SavedDbTarget::from_seed(&seed), &texels, SavedDbProducer::Stencil, SavedPlaneLayouts::default(),
    );
    assert_eq!(derived.stencil, Some(layout));
    let a = Packed { records: vec![(texels.clone(), derived)], rewrites: Vec::new() };
    assert!(depth_layout::select_saved_plane(&a, &p, DsPlane::Stencil, &TransferCaps::default, None).unwrap().is_some());
    let truncated = RegSeed { ctx: seed.ctx[..10].to_vec(), ..Default::default() };
    assert!(depth_layout::SavedDbTarget::from_seed(&truncated).is_none());

    // A hold records the same DB words after either producer history. Without
    // the link, equal packed contents cannot distinguish the two swizzles.
    for original_swizzle in [24, 27] {
        let mut producer = r.clone();
        set(&mut producer, 0x28044, 1 | (original_swizzle << 4));
        assert_eq!(attachment(&producer).unwrap().1.stencil.unwrap().range(), d.stencil.unwrap().range());
        let legacy = Packed {
            records: vec![(texels.clone(), SavedPlaneLayouts { allow_consumer_layout: true, ..Default::default() })],
            rewrites: Vec::new(),
        };
        let picked = depth_layout::select_saved_plane(&legacy, &p, DsPlane::Stencil, &TransferCaps::default, None)
            .unwrap().unwrap();
        assert!(picked.from_consumer);
    }
}

#[test]
fn depthslice5_saved_producer_registers_pass_the_shared_plane_check() {
    for (z, stencil, htile, stencil_plain) in [
        (1, false, false, false), (3, false, true, false), (3, true, true, false),
        (3, true, true, true), (3, true, false, false),
    ] {
        let r = db(z, stencil, htile, stencil_plain);
        let (t, d) = attachment(&r).unwrap();
        let p = target_plan(t, d);
        let record = if z == 1 {
            packed(DEPTH, vk::Format::R16_UNORM, &[0x80, 0x80], 1)
        } else {
            packed(DEPTH, vk::Format::R32_SFLOAT, &0.5f32.to_le_bytes(), 1)
        };
        let evidence = |r: &Regs, record: &SavedTexels, producer, extra| depth_layout::saved_db_evidence(
            depth_layout::SavedDbTarget::from_seed(&RegSeed { ctx: r.ctx.clone(), ..Default::default() }),
            record, producer, extra,
        );
        let pick = |r: &Regs, which, producer, texels: &SavedTexels| {
            let proof = evidence(r, texels, producer, SavedPlaneLayouts::default());
            let a = Packed { records: vec![(texels.clone(), proof)], rewrites: Vec::new() };
            depth_layout::select_saved_plane(&a, &p, which, &TransferCaps::default, None).map(|r| r.is_some())
        };
        assert_eq!(pick(&r, DsPlane::Depth, SavedDbProducer::Depth, &record), Ok(true));
        let mut other = r.clone();
        set(&mut other, 0x28040, ctx_reg(&r, 0x28040) ^ (u32::from(htile) << 29));
        if htile {
            assert_eq!(pick(&other, DsPlane::Depth, SavedDbProducer::Depth, &record), Err(name::TARGET_DEPTH_STORAGE_CHANGED));
        } else {
            set(&mut other, 0x28040, z | (27 << 4));
            assert_eq!(pick(&other, DsPlane::Depth, SavedDbProducer::Depth, &record), Err(name::TARGET_DEPTH_LAYOUT_CHANGED));
        }
        let mut split = r.clone();
        set(&mut split, 0x28050, 1);
        assert_eq!(pick(&split, DsPlane::Depth, SavedDbProducer::Depth, &record), Err(name::TARGET_DEPTH_LAYOUT_CHANGED));
        if stencil {
            let s = packed(STENCIL, vk::Format::R8_UINT, &[73], 1);
            assert_eq!(pick(&r, DsPlane::Stencil, SavedDbProducer::Stencil, &s), Ok(true));
            let mut wrong = r.clone();
            set(&mut wrong, 0x28044, ctx_reg(&r, 0x28044) ^ ((24 ^ 27) << 4));
            assert_eq!(pick(&wrong, DsPlane::Stencil, SavedDbProducer::Stencil, &s), Err(name::TARGET_STENCIL_LAYOUT_CHANGED));
        }
        let derived = evidence(&r, &record, SavedDbProducer::Depth, SavedPlaneLayouts::default());
        assert_eq!(evidence(&r, &record, SavedDbProducer::Depth, derived), derived);
        let wrong = SavedPlaneLayouts { depth: derived.depth.map(|p| SavedDepthLayout { sw_mode: 27, ..p }), ..derived };
        assert_eq!(evidence(&r, &record, SavedDbProducer::Depth, wrong).producer_refusal, Some(name::TARGET_DEPTH_LAYOUT_CHANGED));
    }
}

#[test]
fn depthslice5_saved_hold_uses_its_own_producer_for_referenced_bytes() {
    use crate::gpu::native_frame::{file_host::Save, savefmt};
    use std::fs;
    let dir = std::env::temp_dir().join(format!("depthslice5-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    struct Files(std::path::PathBuf);
    impl Drop for Files {
        fn drop(&mut self) {
            for name in ["meta.txt", "blocks.bin", "blocks.idx", "gimg-0.bin", "gimg-1.bin", "regs-0.bin", "regs-1.bin"] {
                let _ = fs::remove_file(self.0.join(name));
            }
            let _ = fs::remove_dir(&self.0);
        }
    }
    let _files = Files(dir.clone());
    fs::write(dir.join("blocks.idx"), []).unwrap();
    fs::write(dir.join("blocks.bin"), []).unwrap();
    let texels = packed(DEPTH, vk::Format::R32_SFLOAT, &0.5f32.to_le_bytes(), 1);
    let first = savefmt::write_gimg(&dir, 0, std::slice::from_ref(&texels)).unwrap();
    let second = savefmt::write_gimg_with(&dir, 1, &[texels.clone(), texels], &[Some((0, 0)), Some((0, 0))]).unwrap();
    for (i, sw) in [(0, 24), (1, 27)] {
        let mut r = db(3, false, false, false);
        set(&mut r, 0x28040, 3 | (sw << 4));
        savefmt::write_regs(&dir, i, &[(crate::gpu::GFX, RegSeed { ctx: r.ctx, ..Default::default() })]).unwrap();
    }
    let rendered = savefmt::Meta {
        screen: "test".into(), exe: "test".into(),
        frames: vec![
            savefmt::FrameMeta { flip: 1, gimg: Some(first), ..Default::default() },
            savefmt::FrameMeta { flip: 2, gimg: Some(second), ..Default::default() },
        ],
    }.render();
    let mut meta = String::new();
    for line in rendered.lines() {
        meta.push_str(line);
        if line.starts_with("gimg.0.0=") || line.starts_with("gimg.1.0=") {
            meta.push_str(" db_producer=depth");
        }
        meta.push('\n');
    }
    fs::write(dir.join("meta.txt"), &meta).unwrap();
    let save = Save::open(&dir).unwrap();
    let a = save.gpu_images(0).unwrap();
    let b = save.gpu_images(1).unwrap();
    assert_eq!((a[0].1.depth.unwrap().sw_mode, b[0].1.depth.unwrap().sw_mode), (24, 27));
    assert!(!a[0].1.allow_consumer_layout && !b[0].1.allow_consumer_layout);
    assert_eq!(b[1].1, SavedPlaneLayouts { allow_consumer_layout: true, ..Default::default() });
    let (t, d) = attachment(&db(3, false, false, false)).unwrap();
    let p = target_plan(t, d);
    let legacy = Packed { records: vec![b[1].clone()], rewrites: Vec::new() };
    let picked = depth_layout::select_saved_plane(&legacy, &p, DsPlane::Depth, &TransferCaps::default, None).unwrap().unwrap();
    assert!(picked.from_consumer, "neither the hold's unrelated swizzle nor the origin's proof carries over");
    assert_eq!(a[0].0.data, b[0].0.data);
    assert_eq!(b[0].0.data, b[1].0.data);
    for bad in ["db_producer=unknown", "db_producer=depth db_producer=stencil"] {
        fs::write(dir.join("meta.txt"), meta.replacen("db_producer=depth", bad, 1)).unwrap();
        assert!(Save::open(&dir).is_err());
    }
}

#[test]
fn depthslice4_plane_handoff_matches_the_written_layout_and_the_destination() {
    let (t, d) = attachment(&db(1, false, false, false)).unwrap();
    let tex = texture_spec(&words(DEPTH, 7, 24)).unwrap();
    let mut source = refill::entry(DEPTH, tex.layout.unwrap(), vk::Format::R16_UNORM, Made::Texture, 1, 1);
    (source.width, source.height, source.native_made) = (64, 64, true);
    let mut im = NativeImages::new();
    im.refills.transfer_caps = Some(TransferCaps::default());
    im.surf_insert(DEPTH, source);
    assert_eq!(im.preflight_imports(&t, d), Ok(()));
    im.active.surfaces.get_mut(&DEPTH).unwrap().slice = Some(d.dz().slice_stride() / 2);
    assert_eq!(im.preflight_imports(&t, d), Err(name::TARGET_DEPTH_LAYOUT_CHANGED));
    im.active.surfaces.clear();
}

#[test]
fn depthslice4_predraw_snapshot_requires_the_whole_proved_source() {
    let (t, d) = attachment(&db(3, false, false, false)).unwrap();
    let mut im = store_for(t, d);
    let s = texture_spec(&words(DEPTH, 22, 24)).unwrap();
    let arena = empty();
    assert!(im.preflight_side_plane(&arena, &s).is_ok());
    let wrong = texture_spec(&words(DEPTH, 22, 27)).unwrap();
    // Named by the field (`PlaneLayout::view_field`): the swizzle mode is the slice description.
    assert_eq!(im.preflight_side_plane(&arena, &wrong).err(), Some(name::TEXTURE_DEPTH_VIEW_DESC));
    let mut bigger = s.clone();
    bigger.layers = 2;
    bigger.desc.slices = 2;
    assert_eq!(im.preflight_side_plane(&arena, &bigger).err(), Some(name::TARGET_DEPTH_LAYOUT_CHANGED));
    assert!(im.stand.side.is_empty());
    im.active.surfaces.clear();
}

#[test]
fn depthfix_plain_htile_view_requires_the_latest_texels_of_each_requested_layer() {
    let uses = ImageUses { fetch: true, ..ImageUses::default() };
    let arena = empty();
    for (z, stencil, format) in [(1, false, 7), (3, false, 22), (3, true, 22)] {
        for log in 0..4 {
            let mut regs = db(z, stencil, true, false);
            set(&mut regs, 0x28040, z | (24 << 4) | (log << 2) | (1 << 29));
            set(&mut regs, 0x28008, 1 << 13);
            let (t, proof) = attachment(&regs).unwrap();
            let mut images = store_for(t, proof);
            images.unprove_shared(t.base);
            images.mark_depth_cover(t.base, 0, (0, 2), vk::ImageAspectFlags::DEPTH, Must::Whole);

            let mut whole = words(DEPTH, format, 24);
            let dim = if log == 0 { 13 } else { 15 };
            whole[3] = (whole[3] & 0xfff) | (dim << 28) | (24 << 20) | (log << 16);
            whole[4] = 1;
            whole[5] = log << 4;
            let mut last = whole;
            last[4] |= 1 << 16;
            let spec = texture_spec(&last).unwrap();
            let whole_ok = images.survey_texture(&whole, false, uses);

            // A store through a T# with compression off into the HTILE-backed plane is the depth aspect's values given to
            // the colour image (`decide_texture_range`, fixm5depth B; no HTILE fill owed here), and a compressed T# must name
            // the actual metadata (another base is `texture_depth_metadata_base_differs`).
            let mut wrong_meta = whole;
            wrong_meta[6] |= DCC_ENABLE | (1 << 19);
            let storage = images.survey_texture(&whole, true, uses);
            let wrong_meta = images.survey_texture(&wrong_meta, false, uses);

            let range = proof.dz().htile_layers((0, 1)).unwrap();
            images.skipped_wrote(range, false, &[]);
            let skipped_full = images.survey_texture(&whole, false, uses);
            let skipped_outside_view = images.survey_texture(&last, false, uses);
            let copied = images.preflight_side_plane(&arena, &spec).err();

            images.mark_depth_cover(t.base, 0, (0, 1), vk::ImageAspectFlags::DEPTH, Must::Whole);
            let repaired = images.survey_texture(&whole, false, uses);
            let copied_after_repair = images.preflight_side_plane(&arena, &spec).err();
            images.refused_write_levels(t.base, 0, 0, (1, 1));
            let skipped_layer = images.survey_texture(&last, false, uses);
            images.active.surfaces.clear();

            assert!(whole_ok.is_empty(), "{whole_ok:?}, z={z}, samples={}", t.samples);
            // (A store through a multisampled T# is no refusal of the decode since covmsaast: the device's report decides where its view is made.)
            assert!(storage.is_empty(), "{storage:?}");
            if log == 0 {
                assert_eq!(copied, Some(hole::READ_BEFORE_WRITE));
                assert_eq!(copied_after_repair, None);
            } else {
                assert_eq!(copied, Some(name::IMAGE_MSAA_COPY));
                assert_eq!(copied_after_repair, Some(name::IMAGE_MSAA_COPY));
            }
            assert_eq!(wrong_meta, vec![name::TEXTURE_DEPTH_METADATA_BASE]);
            assert_eq!(skipped_full, vec![hole::READ_BEFORE_WRITE]);
            assert!(skipped_outside_view.is_empty());
            assert!(repaired.is_empty());
            assert_eq!(skipped_layer, vec![hole::READ_BEFORE_WRITE]);
        }
    }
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
        im.sampler_cache.compare_formats.insert(depth, supported);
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
    let neighbor = GuestRange { base: META + d.htile_range().unwrap().len, len: 1 };
    assert_eq!(im.guest_sync_refusal_of(&arena, meta), Some(name::IMAGE_GUEST_BYTES_COMPRESSED));
    assert_eq!(im.guest_sync_refusal_of(&arena, stencil), None, "no stencil writer yet");
    assert_eq!(im.guest_sync_refusal_of(&arena, neighbor), None);
    im.mark_depth_cover(DEPTH, 0, (0, 1), vk::ImageAspectFlags::STENCIL, Must::Nothing);
    assert_eq!(im.guest_sync_refusal_of(&arena, stencil), Some(name::IMAGE_GUEST_DEPTH_UNSERVED), "the written HTILE layer is not known expanded");
    assert!(!im.contents.ledger.latest_layer.contains_key(&(DEPTH, 0)));
    assert_eq!(im.active.surfaces[&DEPTH].cells_meeting(&[(meta.base, meta.base + meta.len)]).unwrap(), BTreeSet::from([(0, 0)]));
    im.refill_mark(neighbor);
    assert!(!im.refill_will_serve(DEPTH));
    im.refill_mark(meta);
    assert!(im.refill_will_serve(DEPTH));
    im.active.surfaces.clear();
}


#[test]
fn depthslice6_saved_consumer_checks_each_recorded_dimension_and_packed_plane() {
    let legacy = SavedPlaneLayouts { allow_consumer_layout: true, ..Default::default() };
    let (t, layout) = attachment(&db(3, true, true, false)).unwrap();
    let p = target_plan(t, layout);
    for (plane, record) in [
        (DsPlane::Depth, packed(DEPTH, vk::Format::R32_SFLOAT, &0.5f32.to_le_bytes(), 1)),
        (DsPlane::Stencil, packed(STENCIL, vk::Format::R8_UINT, &[73], 1)),
    ] {
        let pick = |record: SavedTexels, proof| {
            let arena = Packed { records: vec![(record, proof)], rewrites: Vec::new() };
            depth_layout::select_saved_plane(&arena, &p, plane, &TransferCaps::default, None)
                .map(|result| result.map(|selected| selected.from_consumer))
        };
        assert_eq!(pick(record.clone(), legacy), Ok(Some(true)));
        for wrong in [
            SavedTexels { width: 63, ..record.clone() },
            SavedTexels { height: 63, ..record.clone() },
            SavedTexels { layers: 2, ..record.clone() },
            SavedTexels { depth: 0, ..record.clone() },
            SavedTexels { depth: 2, ..record.clone() },
            SavedTexels { levels: 0, ..record.clone() },
            SavedTexels { levels: 2, ..record.clone() },
            SavedTexels { vkformat: vk::Format::R8G8B8A8_UNORM.as_raw(), ..record.clone() },
            SavedTexels { vkformat: if plane == DsPlane::Depth { vk::Format::R8_UINT } else { vk::Format::R32_SFLOAT }.as_raw(), ..record.clone() },
            SavedTexels { data: vec![0], ..record.clone() },
        ] {
            // A saved record that does not fit the plane is another resource's (or covers this one in part): skipped, not refused.
            assert_eq!(pick(wrong, legacy), Ok(None));
        }
        assert_eq!(pick(SavedTexels { base: record.base + 256, ..record.clone() }, legacy), Ok(None));
        let explicit_refused = SavedPlaneLayouts { producer_refusal: Some(plane.storage_error()), ..Default::default() };
        assert_eq!(pick(record, explicit_refused), Err(plane.storage_error()));
    }
}

#[test]
fn depthslice6_saved_consumer_alias_of_other_resource_is_skipped() {
    // The game keeps two resources at one base: a 1920x1080 colour target and a depth array. The save holds the colour record only (or both).
    let legacy = SavedPlaneLayouts { allow_consumer_layout: true, ..Default::default() };
    let (t, layout) = attachment(&db(3, true, true, false)).unwrap();
    let p = target_plan(t, layout);
    for (plane, record) in [
        (DsPlane::Depth, packed(DEPTH, vk::Format::R32_SFLOAT, &0.5f32.to_le_bytes(), 1)),
        (DsPlane::Stencil, packed(STENCIL, vk::Format::R8_UINT, &[73], 1)),
    ] {
        let alias = SavedTexels { width: 1920, height: 1080, layers: 1, vkformat: vk::Format::R16G16B16A16_SFLOAT.as_raw(), ..record.clone() };
        let pick = |records: Vec<(SavedTexels, SavedPlaneLayouts)>| {
            let arena = Packed { records, rewrites: Vec::new() };
            depth_layout::select_saved_plane(&arena, &p, plane, &TransferCaps::default, None)
                .map(|result| result.map(|selected| selected.from_consumer))
        };
        // The alias alone covers nothing of this plane: no pick, and no refusal.
        assert_eq!(pick(vec![(alias.clone(), legacy)]), Ok(None));
        // Beside the record that fits, in either order, the fitting one is the pick.
        assert_eq!(pick(vec![(alias.clone(), legacy), (record.clone(), legacy)]), Ok(Some(true)));
        assert_eq!(pick(vec![(record.clone(), legacy), (alias.clone(), legacy)]), Ok(Some(true)));
        // Must change nothing: the fitting record alone, a record at another base, and an explicit storage refusal answer as before.
        assert_eq!(pick(vec![(record.clone(), legacy)]), Ok(Some(true)));
        assert_eq!(pick(vec![(SavedTexels { base: record.base + 256, ..alias.clone() }, legacy)]), Ok(None));
        let explicit_refused = SavedPlaneLayouts { producer_refusal: Some(plane.storage_error()), ..Default::default() };
        assert_eq!(pick(vec![(record.clone(), explicit_refused)]), Err(plane.storage_error()));
    }
}

#[test]
fn depthslice6_saved_depth_accepts_supported_consumer_swizzles_and_leaves_explicit_proof_strict() {
    let legacy = SavedPlaneLayouts { allow_consumer_layout: true, ..Default::default() };
    for (z, vkformat, bytes) in [(1, vk::Format::R16_UNORM, &[0x80, 0x80][..]),
        (3, vk::Format::R32_SFLOAT, &0.5f32.to_le_bytes()[..])]
    {
        let record = packed(DEPTH, vkformat, bytes, 1);
        for mode in 0..32 {
            let mut regs = db(z, false, false, false);
            set(&mut regs, 0x28040, z | (mode << 4));
            let expected = NativeLayout::for_game(&target_desc(&depth_target_spec(&regs).unwrap(), true).unwrap());
            let (t, layout) = match attachment(&regs) {
                Ok(binding) => binding,
                Err(why) => {
                    assert_eq!(expected.unwrap_err().name(), why);
                    continue;
                }
            };
            let p = target_plan(t, layout);
            let proof = SavedDepthLayout {
                sw_mode: mode, bytes: layout.dz().range().len,
                linear_pitch: None, htile: None,
            };
            let mut arena = Packed { records: vec![(record.clone(), legacy)], rewrites: Vec::new() };
            let select = |a: &Packed| depth_layout::select_saved_plane(a, &p, DsPlane::Depth, &TransferCaps::default, None)
                .map(|result| result.map(|selected| selected.from_consumer));
            assert_eq!(select(&arena), Ok(Some(true)));
            arena.records.push((record.clone(), SavedPlaneLayouts { depth: Some(proof), ..Default::default() }));
            assert_eq!(select(&arena), Ok(Some(false)), "prefer matching explicit evidence when values agree");
            arena.records.remove(0);
            arena.records[0].1.depth.as_mut().unwrap().sw_mode ^= 1;
            assert_eq!(select(&arena), Err(name::TARGET_DEPTH_LAYOUT_CHANGED));

            for samples in [2, 4, 8] {
                let plan = target_plan(TargetSpec { samples, ..t }, layout);
                assert!(depth_layout::select_saved_plane(&arena, &plan, DsPlane::Depth, &TransferCaps::default, None).unwrap().is_none());
            }
        }
    }
}
