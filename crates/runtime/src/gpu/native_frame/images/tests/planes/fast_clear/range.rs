// The range of the clear a proven metadata fill makes, and its order against the readers after it.
//
// Vulkan spec, "Clear Commands": vkCmdClearColorImage and vkCmdClearDepthStencilImage clear "the image subresource ranges"
// named in pRanges ("each element of pRanges ... levelCount and layerCount"), must be called "outside of a render pass
// instance", and take the image in TRANSFER_DST_OPTIMAL or GENERAL. So one clear command names one range: every level and
// every layer of the image for a fill of the whole metadata, or only `base_array_layer..+layer_count` for the slices a bound
// array target owns (`slice_run`). A layer outside the range keeps what it held, and the readback of it shows that.
//
// What a fresh image holds under what no save proves is the pattern of `create.rs` (depth 0.5 / stencil 0 for a depth image,
// magenta for a colour image): the layers a slice clear leaves alone read as the pattern, the layers it names read as the
// fill's value. The command's own arguments are not observable from a recorder (the store calls the device directly), so the
// range is proven in two ways: the pure range builders it calls, and the pixels of every layer after the clear.
use super::*;

const LAYERS: u32 = 4;
const PATTERN_DEPTH: f32 = 0.5;
const PATTERN_COLOR: [u8; 4] = [255, 0, 255, 255];

fn array(layers: u32, slice: u32, count: u32) -> TargetSpec {
    depth_spec(vk::Format::D32_SFLOAT, layers, slice, count)
}

fn htile_size_of(t: &TargetSpec) -> u64 {
    let size = metaclear::htile_size(t.width, t.height, t.layers, t.sw_mode, true).unwrap();
    assert_eq!(size % u64::from(t.layers), 0, "the HTILE of the array divides into one run per slice");
    size
}

/// The depth of layer `layer` after the bind.
fn depth_of(r: &mut Run, layer: u32) -> Vec<u8> {
    depth_plane(r, vk::ImageAspectFlags::DEPTH, layer, 4)
}

fn color_of(r: &mut Run, layer: u32) -> Vec<u8> {
    let image = r.image();
    r.rec.read(image, vk::ImageAspectFlags::COLOR, vk::ImageAspectFlags::COLOR, layer, (64, 64), 64 * 64 * 4)
}

/// Layers `named` read `value`; every other layer reads the pattern the image started with.
fn assert_depth_layers(r: &mut Run, layers: u32, named: std::ops::Range<u32>, value: f32) {
    for layer in 0..layers {
        let want = if named.contains(&layer) { value } else { PATTERN_DEPTH };
        assert!(all_f32(&depth_of(r, layer), want), "layer {layer}: wanted {want} (the clear names layers {named:?})");
    }
}

#[test]
fn depthfix_short_htile_bind_requires_a_fill_and_preserves_uncovered_layers() {
    let Some(_device) = device() else { return };
    let full = array(4, 3, 1);
    let short = array(3, 2, 1);
    let stride = htile_size_of(&full) / 4;
    let before = 0.75;
    let after = 0.25;
    let mut r = bind(full, Made::Depth, &[(DEPTH_HTILE, 4 * stride, metaclear::htile_word(before, false))], Some(htile_bind_of(&full, before, 0, true)));
    let held = r.image();
    let mut holes = HoleList::default();
    let arena = OneRun { base: 0, bytes: Vec::new(), save_holes: Vec::new() };
    let mut rebind = |r: &mut Run, coverage: GuestRange| {
        r.im.meta_filled(coverage, metaclear::htile_word(after, false));
        let before = r.rec.dst_uses();
        let mut io = Io { arena: &arena, rec: &mut r.rec, holes: &mut holes };
        assert_eq!(r.im.target(&mut io, short, Made::Depth, Some(htile_bind_of(&short, after, 0, true)), None).unwrap().image, held);
        r.rec.dst_uses() - before
    };
    let slice2 = DEPTH_HTILE + 2 * stride;
    let slice3 = DEPTH_HTILE + 3 * stride;
    assert_eq!(rebind(&mut r, GuestRange { base: slice3, len: stride }), 0);
    assert!(r.im.start_holes(DEPTH_BASE).is_empty());
    assert_eq!(rebind(&mut r, GuestRange { base: slice2, len: stride / 2 }), 0);
    assert!(r.im.start_holes(DEPTH_BASE).iter().any(|h| h.name == metaclear::name::FILL_PARTIAL));
    assert!(all_f32(&depth_of(&mut r, 2), before));
    assert_eq!(rebind(&mut r, GuestRange { base: slice2, len: stride }), 1);
    assert!(all_f32(&depth_of(&mut r, 2), after));
    assert!(all_f32(&depth_of(&mut r, 3), before));
    assert!(matches!(r.im.refills.meta.find(slice3, slice3 + stride), metaclear::Found::Whole(_)));
    // A fill of the whole shorter prefix still reaches only layers 0..3.
    assert_eq!(rebind(&mut r, GuestRange { base: DEPTH_HTILE, len: 3 * stride }), 1);
    assert!(all_f32(&depth_of(&mut r, 0), after));
    assert!(all_f32(&depth_of(&mut r, 3), before));
}

#[test]
fn depthfix_alias_colour_store_uses_reshape_and_keeps_the_latest_writer_proof() {
    let Some(_device) = device() else { return };
    let t = array(1, 0, 1);
    let m = htile_bind_of(&t, 0.25, 0, true);
    let mut r = bind(t, Made::Depth, &[], Some(m));
    let depth = r.image();
    let mut holes = HoleList::default();
    let arena = OneRun { base: 0, bytes: Vec::new(), save_holes: Vec::new() };
    let uses = ImageUses::default();
    let mut io = Io { arena: &arena, rec: &mut r.rec, holes: &mut holes };

    let mut invalid = depthfix_tsharp(DEPTH_BASE, SIDE, 22, 24);
    invalid[5] |= 1 << 4;
    // MAX_MIP 1: two levels against the plane's one, named by the field (`PlaneLayout::view_field`).
    assert_eq!(r.im.survey_texture(&invalid, false, uses), vec![name::TEXTURE_DEPTH_VIEW_LEVELS]);
    assert_eq!(r.im.texture_used(&mut io, &invalid, false, uses), Err(name::TEXTURE_DEPTH_VIEW_LEVELS));

    let color = depthfix_tsharp(DEPTH_BASE, 64, 71, 27);
    assert_eq!(r.im.texture_used(&mut io, &color, true, uses), Err(name::SURFACE_ALIAS), "one command cannot write two shapes at one base");
    r.im.set_command(1);
    r.im.refused_write_levels(DEPTH_BASE, 0, 0, (0, 1));
    r.im.set_command(2);
    assert!(r.im.survey_texture(&color, true, uses).is_empty());
    let store = r.im.texture_used(&mut io, &color, true, uses).unwrap();
    assert_ne!(store.image, depth);
    assert_eq!(store.format, vk::Format::R16G16B16A16_SFLOAT);
    assert!(r.im.unproven_contents(DEPTH_BASE, 0, 0, (0, 1)).is_some());

    io.rec.image_use(store.image, store.image_aspect, Use::TransferDst);
    let range = full_range(vk::ImageAspectFlags::COLOR, 1, 1);
    unsafe {
        ctx().device.cmd_clear_color_image(io.rec.cmd(), store.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &vk::ClearColorValue { float32: [0.25; 4] }, &[range]);
    }
    r.im.mark_written_levels(DEPTH_BASE, 0, 0, (0, 1));
    r.im.set_command(3);
    assert!(r.im.survey_texture(&color, false, uses).is_empty());
    assert!(r.im.unproven_contents(DEPTH_BASE, 0, 0, (0, 1)).is_none());
    assert_eq!(r.im.texture_used(&mut io, &color, false, uses).unwrap().image, store.image);
    r.im.refused_write_levels(DEPTH_BASE, 0, 0, (0, 1));
    assert_eq!(r.im.unproven_contents(DEPTH_BASE, 0, 0, (0, 1)).map(|(n, _)| n), Some(hole::READ_BEFORE_WRITE));
}

#[test]
fn depthfix_native_depth_read_reuses_the_view_and_supplies_the_strict_snapshot() {
    let Some(_device) = device() else { return };
    let t = array(1, 0, 1);
    let m = htile_bind_of(&t, 0.25, 0, true);
    let mut r = bind(t, Made::Depth, &[(m.base, m.size.unwrap(), metaclear::htile_word(0.25, false))], Some(m));
    let image = r.image();
    let mut holes = HoleList::default();
    let arena = OneRun { base: 0, bytes: Vec::new(), save_holes: Vec::new() };
    let uses = ImageUses::default();
    let words = depthfix_tsharp(DEPTH_BASE, SIDE, 22, 24);
    assert!(r.im.survey_texture(&words, false, uses).is_empty());

    let mut io = Io { arena: &arena, rec: &mut r.rec, holes: &mut holes };
    let view = r.im.texture_used(&mut io, &words, false, uses).unwrap();
    assert_eq!((view.image, view.aspect), (image, vk::ImageAspectFlags::DEPTH));
    assert_eq!(r.im.texture_used(&mut io, &words, false, uses), Ok(view));
    let copy = r.im.texture_pre_draw_copy(&mut io, &words, uses).unwrap();
    assert_ne!(copy.image, view.image);
    assert!(all_f32(&r.rec.read(copy.image, copy.image_aspect, copy.aspect, 0, (SIDE, SIDE), (SIDE * SIDE * 4) as usize), 0.25));

    r.im.memory_written(GuestRange { base: m.base, len: m.size.unwrap() });
    assert_eq!(r.im.survey_texture(&words, false, uses), vec![name::IMAGE_GUEST_BYTES_COMPRESSED]);
    let mut io = Io { arena: &arena, rec: &mut r.rec, holes: &mut holes };
    assert_eq!(r.im.texture_used(&mut io, &words, false, uses), Err(name::IMAGE_GUEST_BYTES_COMPRESSED));
    assert_eq!(r.im.texture_pre_draw_copy(&mut io, &words, uses), Err(name::IMAGE_GUEST_BYTES_COMPRESSED));
}

/// The pure part: the range the clear command gets. A bound target has one level (the target registers refuse a mip other than
/// 0 and a level count other than 1), a surface the store holds has its own, and the range is every one of them.
#[test]
fn the_clear_range_is_every_level_and_layer_or_the_named_slices() {
    for aspect in [vk::ImageAspectFlags::COLOR, vk::ImageAspectFlags::DEPTH, vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL] {
        for (levels, layers) in [(1, 1), (1, 4), (3, 1), (5, 6)] {
            let r = full_range(aspect, levels, layers);
            assert_eq!((r.aspect_mask, r.base_mip_level, r.level_count, r.base_array_layer, r.layer_count), (aspect, 0, levels, 0, layers));
            // Must change nothing: no slices named leaves the whole range as it was.
            let same = layers_range(r, None);
            assert_eq!((same.aspect_mask, same.base_mip_level, same.level_count, same.base_array_layer, same.layer_count), (aspect, 0, levels, 0, layers));
            // The slices name the layers only: the aspect and every level stay.
            for (first, count) in [(0, 1), (1, 1), (layers.saturating_sub(1), 1), (1, 2)] {
                let s = layers_range(r, Some((first, count)));
                assert_eq!((s.aspect_mask, s.base_mip_level, s.level_count, s.base_array_layer, s.layer_count), (aspect, 0, levels, first, count));
            }
        }
    }
    // The slices of an array are a proper part of its metadata: whole array, one slice, a run, and the cases that are none.
    let (lo, size) = (0x1000_u64, 0x4000_u64);
    assert_eq!(slice_run(lo, size, 4, 1, 1), Some((lo + 0x1000, lo + 0x2000)));
    assert_eq!(slice_run(lo, size, 4, 1, 2), Some((lo + 0x1000, lo + 0x3000)));
    assert_eq!(slice_run(lo, size, 4, 3, 1), Some((lo + 0x3000, lo + 0x4000)));
    assert_eq!(slice_run(lo, size, 4, 0, 4), None, "every slice is the whole metadata, not a run of it");
    assert_eq!(slice_run(lo, size, 1, 0, 1), None, "a plain image has no slices");
    assert_eq!(slice_run(lo, size, 4, 3, 2), None, "past the last slice");
    assert_eq!(slice_run(lo, size, 4, 1, 0), None);
    assert_eq!(slice_run(lo, 0x4001, 4, 1, 1), None, "the bytes do not divide evenly by the slices");
}

/// A fill of the whole HTILE of an array is one clear of every layer (the whole-image form); a fill of the run of the bound
/// slices is one clear of those layers only (the slice form, `slice_run`): the other layers keep the pattern. Depth, and depth
/// with the stencil plane.
#[test]
fn an_htile_fill_clears_every_layer_or_only_the_bound_slices() {
    let Some(_g) = device() else { return };
    let f = metaclear::htile_word;
    let value = 0.25_f32;
    // Whole image: four layers bound together, the fill covers all four runs.
    let t = array(LAYERS, 0, LAYERS);
    let size = htile_size_of(&t);
    let mut r = bind(t, Made::Depth, &[(DEPTH_HTILE, size, f(value, false))], Some(htile_bind_of(&t, value, 0, true)));
    r.assert_clear_before_the_first_draw();
    assert!(!r.cleared_lines()[0].contains("slices"), "the whole-image clear names no slices: {:?}", r.im.frame_census.fill_lines);
    assert_depth_layers(&mut r, LAYERS, 0..LAYERS, value);
    // Slice forms: one slice (first, middle, last), and a run of two. Each is one clear, of those layers.
    let per = size / u64::from(LAYERS);
    for (slice, count) in [(0u32, 1u32), (1, 1), (3, 1), (1, 2), (2, 2), (0, 3)] {
        let t = array(LAYERS, slice, count);
        let fill = (DEPTH_HTILE + u64::from(slice) * per, u64::from(count) * per);
        let mut r = bind(t, Made::Depth, &[(fill.0, fill.1, f(value, false))], Some(htile_bind_of(&t, value, 0, true)));
        r.assert_clear_before_the_first_draw();
        assert!(r.cleared_lines()[0].contains(&format!("(slices {}..{})", slice, slice + count)), "slices {slice}+{count}: {:?}", r.im.frame_census.fill_lines);
        assert_depth_layers(&mut r, LAYERS, slice..slice + count, value);
    }
    // A fill wider than the bound run holds it: slices 1..3 of the four take a fill of runs 0..3, and clear their own layers only.
    let t = array(LAYERS, 1, 2);
    let mut r = bind(t, Made::Depth, &[(DEPTH_HTILE, 3 * per, f(value, false))], Some(htile_bind_of(&t, value, 0, true)));
    r.assert_clear_before_the_first_draw();
    assert_depth_layers(&mut r, LAYERS, 1..3, value);
    // A memset in pieces (adjacent fills of one word) holds the whole array together: one clear of every layer.
    let t = array(LAYERS, 0, LAYERS);
    let half = size / 2;
    let mut r = bind(t, Made::Depth, &[(DEPTH_HTILE, half, f(value, false)), (DEPTH_HTILE + half, half, f(value, false))], Some(htile_bind_of(&t, value, 0, true)));
    r.assert_clear_before_the_first_draw();
    assert_depth_layers(&mut r, LAYERS, 0..LAYERS, value);
    // With stencil results: the depth and the stencil plane of the named layers are the fill's; the other layers keep both.
    let ts = depth_spec(vk::Format::D32_SFLOAT_S8_UINT, LAYERS, 2, 1);
    let per = htile_size_of(&ts) / u64::from(LAYERS);
    let mut r = bind(ts, Made::Depth, &[(DEPTH_HTILE + 2 * per, per, f(value, true))], Some(htile_bind_of(&ts, value, 0x15A, false)));
    r.assert_clear_before_the_first_draw();
    for layer in 0..LAYERS {
        let named = layer == 2;
        assert!(all_f32(&depth_of(&mut r, layer), if named { value } else { PATTERN_DEPTH }), "depth layer {layer}");
        let stencil = depth_plane(&mut r, vk::ImageAspectFlags::STENCIL, layer, 1);
        assert!(stencil.iter().all(|&b| b == if named { 0x5A } else { 0 }), "stencil layer {layer}: {:?}", &stencil[..4]);
    }
}

/// The colour forms: a DCC fill of the whole array is one clear of every layer; a fill of the run of the bound slices is one
/// clear of those layers, the others keep the colour pattern.
#[test]
fn a_dcc_fill_clears_every_layer_or_only_the_bound_slices() {
    let Some(_g) = device() else { return };
    let mut spec = color_spec();
    spec.layers = LAYERS;
    // The fill byte 0 is "clear to zero" (`metaclear::dcc_code`): every texel 0.
    let zero = [0u8; 4];
    let per = 0x1000 / u64::from(LAYERS);
    // Whole image.
    let t = TargetSpec { slice: 0, slice_count: LAYERS, ..spec };
    let mut r = bind(t, Made::Color, &[(COLOR_DCC, 0x1000, 0)], Some(dcc_bind_of(0, [0, 0], false)));
    r.assert_clear_before_the_first_draw();
    assert!(!r.cleared_lines()[0].contains("slices"), "{:?}", r.im.frame_census.fill_lines);
    for layer in 0..LAYERS {
        assert!(color_of(&mut r, layer).chunks_exact(4).all(|c| c == zero), "whole image, layer {layer}");
    }
    // Slices: one and a run of two.
    for (slice, count) in [(0u32, 1u32), (1, 1), (3, 1), (1, 2), (2, 2)] {
        let t = TargetSpec { slice, slice_count: count, ..spec };
        let mut r = bind(t, Made::Color, &[(COLOR_DCC + u64::from(slice) * per, u64::from(count) * per, 0)], Some(dcc_bind_of(0, [0, 0], false)));
        r.assert_clear_before_the_first_draw();
        assert!(r.cleared_lines()[0].contains(&format!("(slices {}..{})", slice, slice + count)), "slices {slice}+{count}: {:?}", r.im.frame_census.fill_lines);
        for layer in 0..LAYERS {
            let want = if (slice..slice + count).contains(&layer) { zero } else { PATTERN_COLOR };
            assert!(color_of(&mut r, layer).chunks_exact(4).all(|c| c == want), "slices {slice}+{count}, layer {layer}");
        }
    }
}

/// The order against the first reader: the clear is a `TransferDst` use followed by its command, before the draw and before any
/// use that reads the image after it, and the reader sees the clear's value (the readback is that reader).
#[test]
fn the_clear_is_ordered_before_the_first_draw_and_the_readers_after_it() {
    let Some(_g) = device() else { return };
    let f = metaclear::htile_word;
    let t = array(1, 0, 1);
    let size = htile_size_of(&t);
    let mut r = bind(t, Made::Depth, &[(DEPTH_HTILE, size, f(0.25, false))], Some(htile_bind_of(&t, 0.25, 0, true)));
    r.assert_clear_before_the_first_draw();
    let image = r.image();
    let clear = r.clear_index();
    // A sampled read after the draw: its use comes after the clear's use and command in the log, so the barrier it asks for is
    // recorded after the clear (the use logged before the command is what orders the transfer write).
    let aspect = r.im.active.surfaces[&DEPTH_BASE].aspect;
    r.rec.image_use(image, aspect, Use::Read);
    let at = |ev: &Ev| r.rec.events.iter().position(|e| e == ev).unwrap();
    let dst = at(&Ev::Use(image.as_raw(), "TransferDst".to_string()));
    assert!(r.rec.events.iter().filter(|e| matches!(e, Ev::Use(i, u) if *i == image.as_raw() && u == "TransferDst")).count() >= 2, "the pattern's own first contents and the clear");
    let clear_cmd = at(&Ev::Cmd(clear));
    let draw = at(&Ev::Draw(r.draw));
    let read = r.rec.events.iter().rposition(|e| matches!(e, Ev::Use(i, u) if *i == image.as_raw() && u == "Read")).unwrap();
    assert!(dst < clear_cmd && clear_cmd < draw && draw < read, "order: dst use {dst}, clear command {clear_cmd}, draw {draw}, read {read}");
    // The reader sees the clear's value: the layout moved TRANSFER_DST -> SHADER_READ_ONLY after the clear's command.
    assert_eq!(r.rec.layouts[&image], vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
    assert!(all_f32(&depth_plane(&mut r, vk::ImageAspectFlags::DEPTH, 0, 4), 0.25));
}

/// Must change nothing: a slice target whose bound run is not covered by a fill (another slice's fill, only part of the bound
/// run) records no clear and leaves every layer as it was; the fill is a line of the frame's text, never a clear.
#[test]
fn a_slice_bind_whose_run_is_not_filled_whole_records_no_clear() {
    let Some(_g) = device() else { return };
    let f = metaclear::htile_word;
    let t = array(LAYERS, 1, 2);
    let size = htile_size_of(&t);
    let per = size / u64::from(LAYERS);
    let plain = bind(t, Made::Depth, &[], None);
    let plain_shape = plain.rec.shape();
    let plain_dst = plain.rec.dst_uses();
    drop(plain);
    let cases: Vec<(&str, Run)> = vec![
        ("the fill is another slice", bind(t, Made::Depth, &[(DEPTH_HTILE + 3 * per, per, f(0.25, false))], Some(htile_bind_of(&t, 0.25, 0, true)))),
        ("the fill is part of the bound run", bind(t, Made::Depth, &[(DEPTH_HTILE + per, per, f(0.25, false))], Some(htile_bind_of(&t, 0.25, 0, true)))),
        ("the fill is another word in the run's second half", bind(t, Made::Depth, &[(DEPTH_HTILE + per, per, f(0.25, false)), (DEPTH_HTILE + 2 * per, per, f(1.0, false))], Some(htile_bind_of(&t, 0.25, 0, true)))),
    ];
    for (what, mut r) in cases {
        assert_eq!(r.rec.dst_uses(), plain_dst, "{what}: no clear recorded");
        assert_eq!(r.rec.shape(), plain_shape, "{what}");
        assert!(r.cleared_lines().is_empty(), "{what}: {:?}", r.im.frame_census.fill_lines);
        assert_eq!(r.im.frame_census.fill_lines.len(), 1, "{what}: {:?}", r.im.frame_census.fill_lines);
        assert!(r.im.frame_census.fill_lines[0].contains("not cleared"), "{what}: {:?}", r.im.frame_census.fill_lines);
        assert_depth_layers(&mut r, LAYERS, 0..0, 0.25);
    }
    // No fill pending at all, the array bound by slice: the same commands as the plain bind, every layer the pattern.
    let mut r = bind(t, Made::Depth, &[], Some(htile_bind_of(&t, 0.25, 0, true)));
    assert_eq!(r.rec.shape(), plain_shape);
    assert!(r.im.frame_census.fill_lines.is_empty());
    assert_depth_layers(&mut r, LAYERS, 0..0, 0.25);
}
