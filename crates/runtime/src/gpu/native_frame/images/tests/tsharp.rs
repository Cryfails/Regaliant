use super::*;

#[test]
fn texture_spec_reads_the_games_words() {
    let s = texture_spec(&good()).unwrap();
    assert_eq!((s.format, s.dim, s.levels, s.layers), (vk::Format::R8G8B8A8_UNORM, Dim::D2, 1, 1));
    assert_eq!((s.t.width, s.t.height, s.t.sw_mode), (64, 32, 9));
    assert_eq!((s.base_level, s.view_levels, s.base_layer, s.view_layers), (0, 1, 0, 1));
    assert_eq!((s.swizzle.r, s.swizzle.g, s.swizzle.b, s.swizzle.a), (vk::ComponentSwizzle::R, vk::ComponentSwizzle::G, vk::ComponentSwizzle::B, vk::ComponentSwizzle::A));
    assert_eq!(s.layout.as_ref().unwrap().size(1), 64 * 1024);
}

#[test]
fn wifrange_texture_spec_seals_the_adopted_decode_and_drops_the_stand_in() {
    use crate::gpu::native_frame::issue::allwhy::what_if::wifrange::replay_row;
    use rdna::seal::{Input, Occurrence, Provenance, Run};

    let mut images = NativeImages::<WithImageWhatIf<NoDiag>>::with_diagnostics();
    images.begin_range_replay(Some((9, 1)));
    let input = |words| Input {
        row: replay_row("images/tsharp.rs::texture_spec_mapped", "descriptor.tsharp.unmapped_bits"),
        scenario: "observed", class: "command-input",
        occurrence: Occurrence { command: 10, version: 0, generation: 0 },
        run: Run::Fixture,
        provenance: Provenance::TextureDescriptor { resource: 0, element: None, words, storage: false },
        device_offer: 1, specialization: "compute",
    };
    let uses = ImageUses::default();
    let good = good();
    images.contents.ledger.diagnostics.range_replay().unwrap().texture = Some(input(good));
    assert_eq!(images.spec_face(&good, uses, false).unwrap().format, vk::Format::R8G8B8A8_UNORM);
    let bad = with(6, 1 << 10);
    images.contents.ledger.diagnostics.range_replay().unwrap().texture = Some(input(bad));
    assert_eq!(images.spec_face(&bad, uses, false).unwrap_err(), name::TEXTURE_WORDS);
    let before = images.contents.ledger.diagnostics.range_replay().unwrap().batch.events().count();
    let replay = images.contents.ledger.diagnostics.range_replay().unwrap();
    assert!(replay.batch.events().any(|(event, _, _)| event.branch() == "range.tsharp.bits.accept"));
    assert!(replay.batch.events().any(|(event, _, _)| event.branch() == "range.tsharp.bits.refuse"));

    images.set_run_all(true);
    images.contents.ledger.diagnostics.range_replay().unwrap().texture = Some(input(bad));
    assert!(images.spec_face(&bad, uses, false).is_ok());
    let replay = images.contents.ledger.diagnostics.range_replay().unwrap();
    assert_eq!(replay.batch.events().count(), before);
}

/// A 2D T# the stage's code reads as a 2D array of slice 0 (`ImageUses::array_form`) is the one-layer 2D-array view of its layer,
/// and one the code reads in both forms in a draw is refused. A 2D-array T# and a plain read of a 2D T# are as they were.
#[test]
fn a_2d_t_sharp_read_as_a_2d_array_is_a_one_layer_array() {
    fn plain_only() -> ImageUses {
        ImageUses { store: true, plain_form: true, ..Default::default() }
    }
    let array = ImageUses { sample: true, array_form: true, ..Default::default() };
    let s = texture_spec_view(&good(), false, array, false).unwrap();
    assert_eq!((s.dim, s.layers, s.base_layer, s.view_layers, s.levels), (Dim::D2Array, 1, 0, 1, 1));
    let both = ImageUses { plain_form: true, ..array };
    assert_eq!(texture_spec_view(&good(), false, both, false).unwrap_err(), name::IMAGE_VIEW_FORMS_DIFFER);
    // A storage view of the array form is the one-layer array too (one level, the T#'s base layer), and both forms are refused there too.
    let st = texture_spec_view(&good(), false, array, true).unwrap();
    assert_eq!((st.dim, st.layers, st.base_layer, st.view_layers, st.view_levels), (Dim::D2Array, 1, 0, 1, 1));
    assert_eq!(texture_spec_view(&good(), false, both, true).unwrap_err(), name::IMAGE_VIEW_FORMS_DIFFER);
    assert_eq!(texture_spec_view(&good(), false, plain_only(), true).unwrap().dim, Dim::D2);
    // The plain form, and the default uses, are the 2D view as before.
    let plain = ImageUses { sample: true, plain_form: true, ..Default::default() };
    assert_eq!(texture_spec_view(&good(), false, plain, false).unwrap().dim, Dim::D2);
    assert_eq!(texture_spec(&good()).unwrap().dim, Dim::D2);
    // A 2D-array T# is an array with or without the flag.
    let mut a = good();
    a[3] = (a[3] & 0x0fff_ffff) | (13 << 28);
    a[4] = 3;
    let s = texture_spec_view(&a, false, array, false).unwrap();
    assert_eq!((s.dim, s.layers), (Dim::D2Array, 4));
}

#[test]
fn texture_spec_names_what_it_cannot_map() {
    let n = |w: [u32; 8]| texture_spec(&w).unwrap_err();
    assert_eq!(n(with(6, 1 << 10)), name::TEXTURE_WORDS);
    // (w7 is the metadata address: not read with COMPRESSION_EN clear, covdesc R8.)
    assert!(texture_spec(&with(7, 0x8000)).is_ok());
    // (ARRAY_PITCH of a 2D T# is read and ignored, covdesc2t R3; a quilt of an array type is still refused.)
    assert!(texture_spec(&with(5, 1)).is_ok());
    let mut quilt = good();
    quilt[3] = (good()[3] & 0x0fff_ffff) | (13 << 28);
    quilt[5] = 1;
    assert_eq!(n(quilt), name::TEXTURE_WORDS);
    // Type 10 is a volume now (mode 9, one level): a 64x32 one slice deep.
    let v = texture_spec(&with(3, (good()[3] & 0x0fff_ffff) | (10 << 28))).unwrap();
    assert_eq!((v.dim, v.depth, v.layers, v.levels), (Dim::D3, 1, 1, 1));
    assert_eq!(v.layout.as_ref().unwrap().slice_size, 64 * 32 * 16 * 4);
    for ty in [0u32, 1, 2, 3, 4, 5, 6, 7] {
        assert_eq!(n(with(3, (good()[3] & 0x0fff_ffff) | (ty << 28))), name::TEXTURE_TYPE, "type {ty}");
    }
    // A format with no Vulkan format; a base that is zero. (FORMAT 3, 8_USCALED, is a defined id the table refuses: no unbound rule. DST_SEL 3 is ONE, covdesc2t2.)
    assert_eq!(n(with(1, (good()[1] & !(0x1ff << 20)) | (3 << 20))), name::TEXTURE_FORMAT);
    assert_eq!(texture_spec(&with(3, (good()[3] & !0xfff) | 3)).unwrap().swizzle.r, vk::ComponentSwizzle::ONE);
    assert_eq!(n(with(0, 0)), name::TEXTURE_BASE);
    // Last level past the chain; last below base; more levels than 64 texels can have.
    // (A LAST_LEVEL past a named chain ends the view at MAX_MIP, covdesc2t R8a: `last_level_past_the_chain_clamps_and_backwards_ranges_stay_named`.)
    let mut past = good();
    past[5] = 1 << 4;
    past[3] |= 3 << 16;
    assert_eq!(texture_spec(&past).unwrap().t.last_level, 1);
    // (covdesc2t2 R8b: every mip range has a view: base above last is the one level BASE_LEVEL, a chain longer than the size allows is the size's chain.)
    let backwards = texture_spec(&with(3, (good()[3] & !(0xff << 12)) | (3 << 12) | (2 << 16))).unwrap();
    assert_eq!((backwards.base_level, backwards.view_levels, backwards.levels), (3, 1, 4));
    assert_eq!(texture_spec(&with(5, 9 << 4)).unwrap().levels, 7);
}

#[test]
fn texture_spec_cube_array_and_mips() {
    // A cube (depth field 5 = six faces), three mips (MAX_MIP 2, last level 2).
    let mut w = good();
    w[3] = (w[3] & 0x0fff_ffff) | (11 << 28) | (2 << 16);
    w[4] = 5;
    w[5] = 2 << 4;
    let s = texture_spec(&w).unwrap();
    assert_eq!((s.dim, s.levels, s.layers, s.view_levels, s.view_layers), (Dim::Cube, 3, 6, 3, 6));
    // A cube whose layer count is not a multiple of six is not a cube.
    w[4] = 6;
    assert_eq!(texture_spec(&w).unwrap_err(), name::TEXTURE_TYPE);
    // A 2D array with a base layer: the view starts there.
    let mut a = good();
    a[3] = (a[3] & 0x0fff_ffff) | (13 << 28);
    a[4] = 7 | (2 << 16);
    let s = texture_spec(&a).unwrap();
    assert_eq!((s.dim, s.layers, s.base_layer, s.view_layers), (Dim::D2Array, 8, 2, 6));
    // An array of the game's mode 27 has a layout: the slice XOR is modelled.
    let mut x = good();
    x[3] = (x[3] & !(0x1f << 20) & 0x0fff_ffff) | (13 << 28) | (27 << 20);
    x[4] = 3;
    let s = texture_spec(&x).unwrap();
    assert_eq!(s.layout.unwrap().slice_size, 65536);
}

#[test]
fn swizzle_selectors() {
    let m = swizzle_of(0xfac).unwrap();
    assert_eq!((m.r, m.g, m.b, m.a), (vk::ComponentSwizzle::R, vk::ComponentSwizzle::G, vk::ComponentSwizzle::B, vk::ComponentSwizzle::A));
    let m = swizzle_of(0 | (1 << 3) | (7 << 6) | (4 << 9)).unwrap();
    assert_eq!((m.r, m.g, m.b, m.a), (vk::ComponentSwizzle::ZERO, vk::ComponentSwizzle::ONE, vk::ComponentSwizzle::A, vk::ComponentSwizzle::R));
    // 2 is SQ_SEL_N_BC_1 (one, except a border texel: covdesc2t R5); 3 is SQ_SEL_RESERVED_1, read as ONE (covdesc2t2 R5b).
    assert_eq!(swizzle_of(2).unwrap().r, vk::ComponentSwizzle::ONE);
    assert_eq!(swizzle_of(3).unwrap().r, vk::ComponentSwizzle::ONE);
    assert_eq!(swizzle_of(3 << 3).unwrap().g, vk::ComponentSwizzle::ONE);
}

#[test]
fn texture_spec_reads_resource_level_perf_mod_and_dcc() {
    assert_eq!(unread_field(&TITLE_A), None);
    assert_eq!(unread_field(&TITLE_B), None);
    for w in TITLE_ASSETS {
        assert_eq!(unread_field(&w), None, "{w:08x?}");
    }
    // The decode takes them whatever the resource level bit says; `dcc` is set for A only.
    assert!(texture_spec(&TITLE_A).unwrap().dcc);
    assert!(!texture_spec(&TITLE_B).unwrap().dcc);
    for w in TITLE_ASSETS {
        assert!(!texture_spec(&w).unwrap().dcc, "{w:08x?}");
    }
}

/// Where it matters: the title's run-time chain T# (resource level bit 0, perf_mod 7, 32_FLOAT, sw 9) decodes to the same
/// format, dimension, levels, view range, swizzle and layout as the same words with the bit set, for a store use.
#[test]
fn resource_level_bit_does_not_change_the_decode() {
    let store = ImageUses { store: true, forms: envelope::F_STORE, ..Default::default() };
    let chain = [0x1102_7a00, 0xc160_0000, 0x010d_c1df, 0x9098_0924, 0, 0x0070_0080, 0, 0];
    assert_eq!(chain[2] >> 31, 0);
    let (z, o) = (texture_spec_for(&chain, store).unwrap(), texture_spec_for(&with_level(chain, 1), store).unwrap());
    assert_eq!((z.format, z.dim, z.levels, z.layers), (o.format, o.dim, o.levels, o.layers));
    assert_eq!((z.base_level, z.view_levels, z.base_layer, z.view_layers), (o.base_level, o.view_levels, o.base_layer, o.view_layers));
    assert_eq!((z.swizzle.r, z.swizzle.g, z.swizzle.b, z.swizzle.a), (o.swizzle.r, o.swizzle.g, o.swizzle.b, o.swizzle.a));
    assert_eq!((z.t.width, z.t.height, z.t.sw_mode), (o.t.width, o.t.height, o.t.sw_mode));
    assert_eq!(z.layout.as_ref().map(|l| l.size(z.levels)), o.layout.as_ref().map(|l| l.size(o.levels)));
    assert_eq!(z.format, vk::Format::R32_SFLOAT);
}

/// Must change nothing: the asset T# (bit 31 = 1, 8_8_8_8_UNORM 1024x1024, 11 levels) decodes as before, and an MSAA type
/// refuses the same way with either value of the bit.
#[test]
fn resource_level_bit_changes_nothing_else() {
    let asset = TITLE_ASSETS[1];
    assert_eq!(asset[2] >> 31, 1);
    let s = texture_spec(&asset).unwrap();
    assert_eq!((s.format, s.dim, s.levels, (s.t.width, s.t.height)), (vk::Format::R8G8B8A8_UNORM, Dim::D2, 11, (1024, 1024)));
    for level in [0, 1] {
        // (covdesc2t R6: TYPE 8 is a 1D T#; in mode 9, outside the 1D mask, it is named by its layout.)
        assert_eq!(texture_spec(&tsharp(8, 56, (256, 256), (0, 0, 0), false, level)).unwrap_err(), name::TEXTURE_1D_LAYOUT);
    }
}

/// Where it must change nothing: bits no source proves still refuse, and the DCC fields are read only with the
/// compression bit set and only from bit 15 of w6.
#[test]
fn texture_spec_still_refuses_unproven_bits() {
    let unread = |w: [u32; 8]| unread_field(&w).map(|f| f.0);
    // w2 bits 28, 29 (height high bits that must be zero) and 30 (reserved).
    for (bit, field) in [(28, "height_hi_gap"), (29, "height_hi_gap"), (30, "w2_bit30")] {
        assert_eq!(unread(with(2, good()[2] | (1 << bit))), Some(field), "w2 bit {bit}");
    }
    // w5 bits that are not perf_mod or LOD_HDW_CNT_EN (bit 25): bits 23, 24 and 26 refuse; MIN_LOD_WARN 19:8, 30:27, BIG_PAGE and the ARRAY_PITCH of a 2D T# are
    // read and ignored (covdesc2t R3, R4).
    assert_eq!(unread(with(5, 1 << 8)), None);
    assert_eq!(unread(with(5, 1 << 23)), Some("w5_upper"));
    assert_eq!(unread(with(5, 1 << 24)), Some("w5_upper"));
    assert_eq!(unread(with(5, 1 << 26)), Some("w5_upper"));
    assert_eq!(unread(with(5, 1 << 31)), None);
    assert_eq!(unread(with(5, 1)), None);
    // perf_mod alone (all 8 values) and w2 bit 31 alone are read.
    for v in 0..8u32 {
        assert_eq!(unread(with(5, v << 20)), None, "perf_mod {v}");
    }
    assert_eq!(unread(with(2, good()[2] | (1 << 31))), None);
    // LOD_HDW_CNT_EN (w5 bit 25) and COUNTER_BANK_ID (w6 bits 7:0), measured to feed no texel: read, whatever the value.
    assert_eq!(unread(with(5, 1 << 25)), None);
    for bank in 0..256u32 {
        assert_eq!(unread(with(6, bank)), None, "bank {bank}");
    }
    assert_eq!(unread(with(5, (1 << 25) | (3 << 20))), None);
    // The M2 frames' w6 values (0x5b, 0x88, 0xd7) are banks: read.
    assert!(texture_spec(&with(6, 0x5b)).is_ok());
    assert!(texture_spec(&with(5, 1 << 25)).is_ok());
    // The hardware cache hint can be any of its four values, independently of the counter bank.
    for value in 0..4 {
        assert!(texture_spec(&with(6, 0x5b | (value << 8))).is_ok());
    }
    // (Bit 31 is META_DATA_ADDRESS_LO, a DCC field: not read, covdesc R8.)
    assert_eq!(unread(with(6, 0x8000_00d7)), None);
    assert_eq!(unread(with(6, 0x0000_40d7)), Some("w6"));
    // DCC fields without the compression bit: w6 above the bank and w7 refuse.
    // (covdesc R8: they are the DCC fields, not read; WRITE_COMPRESS_ENABLE, bit 20 of 0x00f6_0000, is the one that still refuses.)
    assert_eq!(unread(with(6, 0x00f6_0000 & !DCC_ENABLE)), Some("w6"));
    assert_eq!(unread(with(6, 0x00e6_0000 & !DCC_ENABLE)), None);
    assert_eq!(unread(with(7, 0x0010_ea7f)), None);
    assert_eq!(texture_spec(&with(6, 0x45b)).unwrap_err(), name::TEXTURE_WORDS);
    // With the compression bit set: w6 bits 10-14 still refuse. The bank, cache hint and DCC fields are read.
    let mut dcc = TITLE_A;
    assert_eq!(unread(dcc), None);
    dcc[6] |= 0xff;
    assert_eq!(unread(dcc), None);
    dcc[6] = TITLE_A[6] | (1 << 8);
    assert_eq!(unread(dcc), None);
    dcc[6] = TITLE_A[6] | (1 << 14);
    assert_eq!(unread(dcc), Some("w6"));
    // w7 alone, without the compression bit in w6, is not read (covdesc R8).
    let mut w7 = TITLE_A;
    w7[6] = 0;
    assert_eq!(unread(w7), None);
}

#[test]
fn the_view_interval_is_the_levels_between_base_and_last() {
    let s = texture_spec(&view_tsharp(6, 1, 5, 1)).unwrap();
    let layout = s.layout.as_ref().unwrap();
    let v = view_fill(&s).expect("a 2D view has an interval");
    assert_eq!((v.base_level, v.last_level), (1, 5));
    // The interval holds mip 1 (its end is the upper bound) and every smaller mip, and nothing of mip 0.
    let m1 = &layout.mips[1];
    assert_eq!(v.hi, m1.offset + ((m1.pitch as u64 * m1.padded_height as u64) << layout.elem_log2));
    assert!(v.hi < layout.slice_size && layout.mips[0].offset >= v.hi);
    assert_eq!(v.lo, 0, "the last level is in the mip tail: the tail block comes first");
    // The whole chain is the interval [0, slice) (BASE_LEVEL 0): the same bytes as before.
    let full = view_fill(&texture_spec(&view_tsharp(6, 0, 5, 1)).unwrap()).unwrap();
    assert_eq!((full.lo, full.hi), (0, layout.slice_size));
    // A view that ends above the tail starts at that mip's offset.
    let up = view_fill(&texture_spec(&view_tsharp(6, 0, 1, 1)).unwrap()).unwrap();
    assert_eq!(up.lo, layout.mips[1].offset);
    assert_eq!(up.hi, layout.slice_size);
}

#[test]
fn a_gap_inside_the_view_or_a_save_hole_at_the_base_is_still_named() {
    use crate::gpu::native_frame::issue::seam::fakes::OneRun;
    let s = texture_spec(&view_tsharp(6, 1, 5, 1)).unwrap();
    let layout = s.layout.as_ref().unwrap();
    let v = view_fill(&s).unwrap();
    let base = s.t.base;
    let run = |len: u64, holes: Vec<(GuestRange, String)>| OneRun { base, bytes: vec![0u8; len as usize], save_holes: holes };
    // The run stops inside the view interval: a gap, named, nothing uploaded.
    let (mut names, mut st, mut rg) = (BTreeSet::new(), Vec::new(), Vec::new());
    let done = upload_layers(base, 1, layout, Some(&v), &run(v.hi - 16, Vec::new()), &mut names, &mut st, &mut rg);
    assert!(done.is_empty() && rg.is_empty() && !names.is_empty(), "{names:?}");
    // The save names the texture as GPU written at its base, which is below the view's bytes (lo is 0 here, so a view
    // that starts above the base is the case that needs the explicit probe; use a view whose last level is 1).
    let up = texture_spec(&view_tsharp(6, 0, 1, 1)).unwrap();
    let uv = view_fill(&up).unwrap();
    assert!(uv.lo > 0);
    let ghole = vec![(GuestRange { base, len: 1 }, "gpu_image_contents".to_string())];
    let (mut names, mut st, mut rg) = (BTreeSet::new(), Vec::new(), Vec::new());
    let done = upload_layers(base, 1, up.layout.as_ref().unwrap(), Some(&uv), &run(layout.slice_size, ghole), &mut names, &mut st, &mut rg);
    assert!(done.is_empty());
    assert_eq!(names.into_iter().collect::<Vec<_>>(), vec![hole::READ_BEFORE_WRITE.to_string()]);
}

#[test]
fn a_view_outside_the_filled_levels_is_refused_by_name() {
    // The surface was made by a T# viewing levels 1 to 3: a later T# of the same base viewing 1 to 3 or 2 to 3 is
    // inside, 0 to 3 or 1 to 4 is not. The refusal is `texture_view_unfilled`; `view()` binds a VkImageView of exactly
    // base_level..=last_level, so a lookup through a T# inside the filled levels cannot reach a level outside them.
    assert!(levels_filled((1, 3), 1, 3));
    assert!(levels_filled((1, 3), 2, 3));
    assert!(!levels_filled((1, 3), 0, 3));
    assert!(!levels_filled((1, 3), 1, 4));
    assert_eq!(name::TEXTURE_VIEW_UNFILLED, "texture_view_unfilled");
    // The interval a new image counts as filled: the creating view's when the save proved what it looked up, else every level
    // (the hole pattern is everywhere, named: the contents proof answers for each level).
    assert_eq!(filled_interval(Some((1, 3)), true, false, false, 9), (1, 3));
    assert_eq!(filled_interval(Some((1, 3)), true, false, true, 9), (0, 8), "the save named a hole: the pattern is everywhere");
    assert_eq!(filled_interval(Some((1, 3)), true, true, false, 9), (0, 8), "a start hole");
    assert_eq!(filled_interval(Some((1, 3)), false, false, false, 9), (0, 8), "no layout");
    assert_eq!(filled_interval(None, true, false, false, 9), (0, 8));
    // A layout the old and the native tiling disagree on gives no interval (the whole slice is read: never trusted).
    let mut s = texture_spec(&view_tsharp(6, 1, 5, 1)).unwrap();
    s.layers = 2;
    assert!(view_fill(&s).is_none());
}

#[test]
fn a_volume_is_sized_by_the_thick_block_of_the_address_library() {
    use super::super::compute::GuestRange;
    // 4-byte elements, 64 KiB S: Block1K_3d is 8x8x4, grown by 2 bits each way: 32x32x16 elements = 64 KiB. 256x256 is
    // whole blocks; 4 slices round up to 16: 256 x 256 x 16 x 4 bytes.
    assert_eq!(texture_bytes(&volume(0x1000_0000, 4, 9)), Ok(GuestRange { base: 0x1000_0000, len: 256 * 256 * 16 * 4 }));
    assert_eq!(texture_bytes(&volume(0x1000_0000, 16, 9)), Ok(GuestRange { base: 0x1000_0000, len: 256 * 256 * 16 * 4 }));
    assert_eq!(texture_bytes(&volume(0x1000_0000, 17, 9)), Ok(GuestRange { base: 0x1000_0000, len: 256 * 256 * 32 * 4 }));
    // The 4 KiB S mode (5) has the same rule with a 4 KiB block: 8x16x8 elements of 4 bytes, so 4 slices round up to 8. The XOR S mode
    // (25) has the 64 KiB block of mode 9; the thin Z_X and R_X modes (24, 27) the 2D block of 128x128 elements with a depth of 1.
    assert_eq!(texture_bytes(&volume(0x1000_0000, 4, 5)), Ok(GuestRange { base: 0x1000_0000, len: 256 * 256 * 8 * 4 }));
    assert_eq!(texture_bytes(&volume(0x1000_0000, 4, 25)), Ok(GuestRange { base: 0x1000_0000, len: 256 * 256 * 16 * 4 }));
    assert_eq!(texture_bytes(&volume(0x1000_0000, 4, 27)), Ok(GuestRange { base: 0x1000_0000, len: 256 * 256 * 4 * 4 }));
    // A 2D-only mode and a missing base are refused by name; a second level is laid out (`for_game_3d`: the whole chain of the volume), and a
    // level range that runs backwards is the mip range refusal as for any T#.
    assert_eq!(texture_bytes(&volume(0x1000_0000, 4, 6)), Err(name::TEXTURE_3D_MODE));
    let mut two = volume(0x1000_0000, 4, 9);
    two[5] |= 1 << 4;
    let two_len = NativeLayout::for_game_3d(&SurfaceDesc { sw_mode: 9, format: 56, width: 256, height: 256, levels: 2, slices: 4, linear_pitch: None }).unwrap().slice_size;
    assert_eq!(texture_bytes(&two), Ok(GuestRange { base: 0x1000_0000, len: two_len }));
    assert!(two_len > 256 * 256 * 16 * 4);
    let mut based = volume(0x1000_0000, 4, 9);
    based[3] |= 1 << 12;
    // A view of level 1 with no MAX_MIP: the resource holds at least the levels up to the base (covdesc2t2 R8b), the extent of two levels.
    assert_eq!(texture_bytes(&based), texture_bytes(&two));
    assert_eq!(texture_bytes(&volume(0, 4, 9)), Err(name::TEXTURE_BASE));
    // The read path makes a volume of the same T#, and refuses by the same names.
    let s = texture_spec(&volume(0x1000_0000, 4, 9)).unwrap();
    assert_eq!((s.dim, s.depth, s.layers, s.view_layers), (Dim::D3, 4, 1, 1));
    assert_eq!(s.layout.as_ref().unwrap().slice_size, 256 * 256 * 16 * 4);
    assert_eq!(texture_spec(&volume(0x1000_0000, 4, 6)).unwrap_err(), name::TEXTURE_3D_MODE);
    assert_eq!(texture_spec(&volume(0x1000_0000, 4, 5)).unwrap().layout.unwrap().slice_size, 256 * 256 * 8 * 4);
    let s2 = texture_spec(&two).unwrap();
    assert_eq!((s2.dim, s2.levels, s2.depth), (Dim::D3, 2, 4));
    assert_eq!(s2.layout.as_ref().unwrap().slice_size, two_len);
    let sb = texture_spec(&based).unwrap();
    assert_eq!((sb.levels, sb.base_level, sb.view_levels), (2, 1, 1));
}

#[test]
fn the_thick_layout_is_sized_as_texture_3d_bytes_sizes_it() {
    // The two measured volumes of the title (40x23x9 of 4 bytes, 320x180x72 of 8 bytes), the 8x8x8 and 32x32x32 ones, and
    // one of each element size.
    for (size, fmt) in [((40, 23, 9), 56u16), ((320, 180, 72), 64), ((8, 8, 8), 56), ((32, 32, 32), 56), ((100, 37, 21), 14), ((70, 33, 17), 1), ((50, 20, 9), 77)] {
        let l = thick(size.0, size.1, size.2, fmt);
        let want = texture_bytes(&volume_of(0x1000_0000, size, fmt as u32)).unwrap();
        assert_eq!(l.slice_size, want.len, "{size:?} fmt {fmt}");
        assert_eq!(l.block_log2, 16);
    }
    // The memory gaps of the title's volumes: 0x10f5f60000, 0x10f84e0000 and 0x10faa60000 are 320x192x80 of 8 bytes
    // apart (a thin 2D array would be 0x2880000), and the 40x23x9 one is 0x20000 long (the next surface is 0x10d9040000).
    assert_eq!(thick(320, 180, 72, 64).slice_size, 0x258_0000);
    assert_eq!(0x10f5_f600_00u64 + 0x258_0000, 0x10f8_4e00_00);
    assert_eq!(0x10f8_4e00_00u64 + 0x258_0000, 0x10fa_a600_00);
    assert_eq!(thick(40, 23, 9, 56).slice_size, 0x2_0000);
    assert_eq!(0x10d9_0200_00u64 + 0x2_0000, 0x10d9_0400_00);
}

#[test]
fn the_thick_layout_refuses_what_it_does_not_model() {
    let d = |sw, levels, fmt| SurfaceDesc { sw_mode: sw, format: fmt, width: 40, height: 23, levels, slices: 9, linear_pitch: None };
    // Linear stays refused as thick; a mode the 3D mask does not hold is not on the chip for a volume; the other
    // thick modes (5, 25) are laid out now (`detile::for_game_3d`, one test per mode in detile.rs).
    assert_eq!(NativeLayout::for_game_3d(&d(0, 1, 56)).unwrap_err(), Refusal::ThickUnmodeled);
    assert_eq!(NativeLayout::for_game_3d(&d(1, 1, 56)).unwrap_err(), Refusal::SwizzleModeNotOnChip);
    assert_eq!(NativeLayout::for_game_3d(&d(23, 1, 56)).unwrap_err(), Refusal::SwizzleModeNotOnChip);
    assert!(NativeLayout::for_game_3d(&d(5, 1, 56)).is_ok());
    assert!(NativeLayout::for_game_3d(&d(25, 1, 56)).is_ok());
    assert!(NativeLayout::for_game_3d(&d(9, 2, 56)).is_ok(), "a second level is laid out");
    // A block format (BC1) is refused by the T# decode before it gets here, and by the layout.
    assert_eq!(texture_spec(&volume_of(0x1000_0000, (8, 8, 8), 169)).unwrap_err(), name::TEXTURE_3D_MIPS);
    assert_eq!(NativeLayout::for_game_3d(&d(9, 1, 169)).unwrap_err(), Refusal::ThickUnmodeled);
    // Every 64 KiB S pattern of the five element sizes keeps all its bits inside the block (the gate does not fire).
    for fmt in [1u16, 14, 56, 64, 77] {
        assert!(NativeLayout::for_game_3d(&SurfaceDesc { sw_mode: 9, format: fmt, width: 33, height: 33, levels: 1, slices: 17, linear_pitch: None }).is_ok(), "{fmt}");
    }
}

#[test]
fn a_write_through_an_unmapped_mip_range_is_bounded_by_the_whole_chain_and_never_by_less() {
    use super::super::compute::GuestRange;
    // 8192x128 in the 64 KiB R_X mode (27), 4-byte elements: the view reaches level 4 of a resource whose MAX_MIP says 3.
    let dst = 4 | (5 << 3) | (6 << 6) | (7 << 9);
    let base = 0x10f4_8600_00u64;
    let w = [(base >> 8) as u32, (56 << 20) | (3 << 30), 0x7ff | (127 << 14) | (1 << 31), dst | (27 << 20) | (9 << 28) | (4 << 16) | (1 << 12), 0, 3 << 4, 0, 0];
    // (covdesc2t R8a: a LAST_LEVEL past MAX_MIP ends the view at MAX_MIP, so this T# names the resource's own four levels and its extent is the exact one.)
    assert_eq!(texture_bytes(&w).unwrap(), texture_write_bytes(&w).unwrap());
    // A BASE_LEVEL past the chain is the chain's last level (covdesc2t2 R8b): the exact extent is the named chain's, the write bound is the whole chain the size allows.
    let four = w;
    let mut w = w;
    w[3] = dst | (27 << 20) | (9 << 28) | (6 << 16) | (5 << 12);
    assert_eq!(texture_bytes(&w), texture_bytes(&four));
    // Every range has an exact extent now, so the write bound is that extent (no range is left unmapped for it to widen to the whole chain).
    let bound = texture_write_bytes(&w).unwrap();
    assert_eq!(bound.base, base);
    assert_eq!(bound, texture_bytes(&four).unwrap());
    // A resource of any level count the size allows is sized, and no more than the whole chain the size allows (the layout's own extent).
    let whole = texture_spec_levels(&w, true, true, false, ImageUses::default()).map(|s| s.desc).and_then(|d| extent_bytes(&d)).unwrap();
    for levels in 1..=14 {
        let mut ok = w;
        ok[3] = dst | (27 << 20) | (9 << 28);
        ok[5] = (levels - 1) << 4;
        if let Ok(r) = texture_bytes(&ok) {
            assert!(r.len <= whole, "levels {levels}: {} > {whole}", r.len);
        }
    }
    // Where it must change nothing: a T# the exact path sizes is sized by it.
    assert_eq!(texture_write_bytes(&good()), texture_bytes(&good()));
    assert_eq!(texture_write_bytes(&good()), Ok(GuestRange { base: 0x1000_0000, len: 64 * 1024 }));
    // And one it refuses for another reason stays refused.
    assert_eq!(texture_write_bytes(&with(3, (good()[3] & 0x0fff_ffff) | (8 << 28))), Err(name::TEXTURE_1D_LAYOUT));
}

#[test]
fn the_view_check_asks_only_for_the_levels_the_view_reads() {
    let none = |_: u32| false;
    // Filled (0,0) like a level-0 store's image (the Hi-Z chain of 9 levels).
    // A store-only view of an unfilled level passes.
    assert_eq!(view_levels_check((0, 0), 3, 3, true, false, none, none), None);
    // A storage view that reads is one level: the base.
    assert_eq!(view_levels_check((0, 0), 3, 8, true, true, none, none), Some(name::TEXTURE_VIEW_UNFILLED));
    assert_eq!(view_levels_check((0, 0), 0, 8, true, true, none, none), None);
    // A plain read of 0..8 reaches the unfilled levels.
    assert_eq!(view_levels_check((0, 0), 0, 8, false, true, none, none), Some(name::TEXTURE_VIEW_UNFILLED));
    // A level a command that ran wrote counts.
    assert_eq!(view_levels_check((0, 0), 0, 2, false, true, |l| l > 0, none), None);
    // A refused writer of the level: the read is refused under its root name.
    assert_eq!(view_levels_check((0, 0), 0, 8, false, true, none, |l| l == 4), Some(hole::READ_BEFORE_WRITE));
    // Must change nothing: with no writer tried, a read of an unfilled level is still `texture_view_unfilled`, and
    // levels inside the filled interval pass.
    assert_eq!(view_levels_check((1, 3), 1, 3, false, true, none, none), None);
    assert_eq!(view_levels_check((1, 3), 0, 3, false, true, none, none), Some(name::TEXTURE_VIEW_UNFILLED));
}

#[test]
fn view_min_lod_maps_every_value_the_view_can_hold() {
    // The T# decode takes any MIN_LOD (4.8 fixed point, w1 bits 19:8); the view decides.
    let mut w = good();
    w[5] = 3 << 4;
    w[3] |= 3 << 16;
    let at = |lod: u32| {
        let mut x = w;
        x[1] |= lod << 8;
        texture_spec(&x).unwrap()
    };
    assert_eq!(at(0).t.min_lod, 0);
    let s = at(0x180);
    assert_eq!((s.t.min_lod, s.view_levels), (0x180, 4));
    // Zero needs no extension; a nonzero value needs the feature and a sampled view.
    assert_eq!(view_min_lod(&at(0).t, 4, false, false, ImageUses::default()), Ok(0));
    assert_eq!(view_min_lod(&at(0).t, 4, true, false, ImageUses::default()), Ok(0));
    assert_eq!(view_min_lod(&s.t, 4, false, true, ImageUses::default()), Ok(0x180));
    assert_eq!(view_min_lod(&s.t, 4, false, false, ImageUses::default()), Err(name::TEXTURE_MIN_LOD));
    // A storage (write) view carries no minLod on any device (ISA Tables 45 and 46: a load or store names its own level): Ok(0), never a refusal.
    assert_eq!(view_min_lod(&s.t, 4, true, true, ImageUses::default()), Ok(0));
    assert_eq!(view_min_lod(&s.t, 4, true, false, ImageUses::default()), Ok(0));
    // Up to the last level's index (levels - 1, BASE_LEVEL 0) maps; past it is the Vulkan VUID's refusal. 4.8 allows up to 15.996.
    assert_eq!(view_min_lod(&at(3 * 256).t, 4, false, true, ImageUses::default()), Ok(3 * 256));
    assert_eq!(view_min_lod(&at(3 * 256 + 1).t, 4, false, true, ImageUses::default()), Err(name::TEXTURE_MIN_LOD_RANGE));
    assert_eq!(view_min_lod(&at(0xf00).t, 16, false, true, ImageUses::default()), Ok(0xf00));
    assert_eq!(view_min_lod(&at(0xf01).t, 16, false, true, ImageUses::default()), Err(name::TEXTURE_MIN_LOD_RANGE));
    assert_eq!(view_min_lod(&at(0xfff).t, 16, false, true, ImageUses::default()), Err(name::TEXTURE_MIN_LOD_RANGE));
}

#[test]
fn view_min_lod_is_an_absolute_level_index_not_relative_to_base_level() {
    // The T# MIN_LOD is the Vulkan view's minLod, an index of the image's levels (PAL BuildImageSrd copies it beside a separate
    // base_level; Vulkan: d' = max(level_base + clamp(lambda, 0, q), minLod), minLod <= level_base + q).
    // A view of levels 2..=5 (BASE_LEVEL 2, LAST_LEVEL 5: four levels, last absolute index 5).
    let mut w = good();
    w[5] = 6 << 4;
    w[3] |= (2 << 12) | (5 << 16);
    let at = |lod: u32| {
        let mut x = w;
        x[1] |= lod << 8;
        texture_spec(&x).unwrap()
    };
    let s = at(0x400);
    assert_eq!((s.base_level, s.view_levels, s.t.min_lod), (2, 4, 0x400));
    // The value passes raw: no BASE_LEVEL shift in either direction.
    assert_eq!(view_min_lod(&s.t, s.view_levels, false, true, ImageUses::default()), Ok(0x400));
    // Past the view-relative bound (levels - 1 = 3) and up to the absolute last index (5) maps; one step past it refuses.
    assert_eq!(view_min_lod(&at(4 * 256).t, 4, false, true, ImageUses::default()), Ok(4 * 256));
    assert_eq!(view_min_lod(&at(5 * 256).t, 4, false, true, ImageUses::default()), Ok(5 * 256));
    assert_eq!(view_min_lod(&at(5 * 256 + 1).t, 4, false, true, ImageUses::default()), Err(name::TEXTURE_MIN_LOD_RANGE));
    // At or below BASE_LEVEL * 256 the clamp cannot change d' = max(level_base + clamp(lambda, 0, q), minLod) (Vulkan, Image Level(s)
    // Selection): the view carries none, with or without the feature, sampled or storage (covdesc R3).
    assert_eq!(view_min_lod(&at(0x100).t, 4, false, true, ImageUses::default()), Ok(0));
    assert_eq!(view_min_lod(&at(0x200).t, 4, false, true, ImageUses::default()), Ok(0));
    assert_eq!(view_min_lod(&at(0x200).t, 4, false, false, ImageUses::default()), Ok(0));
    assert_eq!(view_min_lod(&at(0x200).t, 4, true, false, ImageUses::default()), Ok(0));
    assert_eq!(view_min_lod(&at(0x201).t, 4, false, true, ImageUses::default()), Ok(0x201));
    assert_eq!(view_min_lod(&at(0x201).t, 4, false, false, ImageUses::default()), Err(name::TEXTURE_MIN_LOD));
    assert_eq!(view_min_lod(&at(0x201).t, 4, true, true, ImageUses::default()), Ok(0));
    // The feature and sampled-view rules are unchanged by the base level.
    assert_eq!(view_min_lod(&at(0x400).t, 4, false, false, ImageUses::default()), Err(name::TEXTURE_MIN_LOD));
    assert_eq!(view_min_lod(&at(0x400).t, 4, true, true, ImageUses::default()), Ok(0));
    // Must change nothing: MIN_LOD 0 on the same view needs no extension and carries 0.
    assert_eq!(view_min_lod(&at(0).t, 4, false, false, ImageUses::default()), Ok(0));
    assert_eq!(view_min_lod(&at(0).t, 4, true, false, ImageUses::default()), Ok(0));
}

#[test]
fn a_store_through_a_dcc_t_sharp_voids_the_pending_metadata_fills_over_its_metadata_on_either_path() {
    // The T# of the extent test above: 3840x2160 RGBA16F, metadata 0x10ea7f8000 + 0x48000.
    let dst = 4 | (5 << 3) | (6 << 6) | (7 << 9);
    let w = |dcc: bool| [0x0010_0000, (71 << 20) | ((3839 & 3) << 30), (3839 >> 2) | (2159 << 14), dst | (27 << 20) | (9 << 28), 0, 0, if dcc { DCC_ENABLE | DCC_PIPE_ALIGNED | (0x80 << 24) } else { 0 }, 0x0010_ea7f];
    let (lo, size) = (0x10ea_7f80_00u64, 0x48000u64);
    let filled = |others: &[(u64, u64)]| {
        let mut s = NativeImages::new();
        s.meta_filled(GuestRange { base: lo, len: size }, 0x1234_5678);
        for &(b, n) in others {
            s.meta_filled(GuestRange { base: b, len: n }, 0x1111_1111);
        }
        s
    };
    // The one rule: the T#'s metadata from its address to the end of its extent; a size the T# does not prove voids from the address on.
    let spec = texture_spec(&w(true)).unwrap();
    assert_eq!(texture_dcc_write_void(&w(true), Some(&spec)), Some((lo, lo + size)));
    assert_eq!(texture_dcc_write_void(&w(true), None), Some((lo, u64::MAX)));
    assert_eq!(texture_dcc_write_void(&w(false), None), None);
    // A store that was not recorded (`unrun_texture_write`): the fill over the metadata is gone, one just past it stays.
    let mut s = filled(&[(lo + size, 0x100)]);
    assert_eq!(s.refills.meta.find(lo, lo + size), metaclear::Found::Whole(metaclear::MetaFill { lo, hi: lo + size, word: 0x1234_5678, index: 0 }));
    ImageStore::unrun_texture_write(&mut s, &w(true));
    assert_eq!(s.refills.meta.find(lo, lo + size), metaclear::Found::None);
    assert_ne!(s.refills.meta.find(lo + size, lo + size + 0x100), metaclear::Found::None);
    // Where it must change nothing: a T# without compression, and a fill below the metadata.
    let mut s = filled(&[(lo - 0x1000, 0x100)]);
    ImageStore::unrun_texture_write(&mut s, &w(false));
    assert_ne!(s.refills.meta.find(lo, lo + size), metaclear::Found::None);
    ImageStore::unrun_texture_write(&mut s, &w(true));
    assert_ne!(s.refills.meta.find(lo - 0x1000, lo - 0xf00), metaclear::Found::None);
}

#[test]
fn an_unrun_store_voids_only_the_metadata_of_the_levels_and_layers_its_t_sharp_views() {
    use metaclear::Found;
    let dst = 4 | (5 << 3) | (6 << 6) | (7 << 9);
    let on = DCC_ENABLE | DCC_PIPE_ALIGNED;
    let words = |width: u32, height: u32| {
        let (width, height) = (width - 1, height - 1);
        [0x0010_0000, (71 << 20) | ((width & 3) << 30), (width >> 2) | (height << 14), dst | (27 << 20) | (9 << 28), 0, 0, on | (0x80 << 24), 0x0010_ea7f]
    };
    let lo = 0x10ea_7f80_00u64;
    let filled = |size: u64| {
        let mut s = NativeImages::new();
        s.meta_filled(GuestRange { base: lo, len: size }, 0x1234_5678);
        s
    };
    let kept = |s: &metaclear::Pending, a: u64, b: u64| matches!(s.find(lo + a, lo + b), Found::Whole(_));
    let gone = |s: &metaclear::Pending, a: u64, b: u64| s.find(lo + a, lo + b) == Found::None;
    // The write voids `void` of a `size` byte extent, and the bytes on each side of it stay.
    let run = |w: [u32; 8], size: u64, void: (u64, u64)| {
        let mut s = filled(size);
        ImageStore::unrun_texture_write(&mut s, &w);
        assert!(gone(&s.refills.meta, void.0, void.1), "{void:x?}");
        if void.0 > 0 {
            assert!(kept(&s.refills.meta, 0, void.0), "{void:x?}");
        }
        if void.1 < size {
            assert!(kept(&s.refills.meta, void.1, size), "{void:x?}");
        }
    };
    // 1920x1080 RGBA16F of four levels: level 3 at 0..0x1000, level 2 to 0x3000, level 1 to 0x9000, level 0 to 0x1d000.
    let mut chain = words(1920, 1080);
    chain[5] = 3 << 4;
    chain[3] |= 3 << 16;
    let view = |first: u32, last: u32| {
        let mut w = chain;
        w[3] = (w[3] & !(0xff << 12)) | (first << 12) | (last << 16);
        w
    };
    run(view(1, 1), 0x1d000, (0x3000, 0x9000));
    run(view(0, 0), 0x1d000, (0x9000, 0x1d000));
    run(view(1, 2), 0x1d000, (0x1000, 0x9000));
    // A view of the whole chain, and a single level resource, void their whole extent as before.
    run(view(0, 3), 0x1d000, (0, 0x1d000));
    run(words(3840, 2160), 0x48000, (0, 0x48000));
    // A 2D array of two slices: the view of the second slice leaves the first slice's metadata; both slices void both.
    let mut array = words(3840, 2160);
    array[3] = (array[3] & 0x0fff_ffff) | (13 << 28);
    array[4] = 1;
    let mut second = array;
    second[4] = 1 | (1 << 16);
    run(second, 0x90000, (0x48000, 0x90000));
    run(array, 0x90000, (0, 0x90000));
    // A chain the T# does not prove (MAX_MIP 0 under a LAST_LEVEL above 0) voids from its address on, as before.
    let mut open = chain;
    open[5] = 0;
    let mut s = filled(0x1d000);
    s.meta_filled(GuestRange { base: lo + 0x40000, len: 0x100 }, 0x1111_1111);
    ImageStore::unrun_texture_write(&mut s, &open);
    assert!(gone(&s.refills.meta, 0, 0x1d000) && gone(&s.refills.meta, 0x40000, 0x40100));
}

#[test]
fn the_extent_of_a_texture_dcc_is_addrlibs_for_the_allocation_the_t_sharp_describes() {
    // RGBA16F in 64 KiB R_X (27) with the DCC fields of the T#: pipe aligned (w6 bit 19), compression enable (bit 21),
    // the metadata address 0x10ea7f8000 (address bits 47:8 = 0x10ea7f80: low byte in w6 bits 31:24, the rest in w7).
    let dst = 4 | (5 << 3) | (6 << 6) | (7 << 9);
    let words = |sw: u32, w6: u32, width: u32, height: u32| {
        let (width, height) = (width - 1, height - 1);
        [0x0010_0000, (71 << 20) | ((width & 3) << 30), (width >> 2) | (height << 14), dst | (sw << 20) | (9 << 28), 0, 0, w6 | (0x80 << 24), 0x0010_ea7f]
    };
    let w = |sw: u32, w6: u32| words(sw, w6, 3840, 2160);
    let on = DCC_ENABLE | DCC_PIPE_ALIGNED;
    let s = texture_spec(&w(27, on)).unwrap();
    assert!(s.dcc);
    // The size is the game's own: 0x48000 for this surface.
    assert_eq!(texture_dcc_meta(&s), Ok((0x10ea_7f80_00, 0x48000)));
    // Without compression the metadata words are not read (covdesc R8): the T# is a plain one, with no DCC and no metadata extent.
    let plain = texture_spec(&w(27, 0)).unwrap();
    assert!(!plain.dcc);
    assert_eq!(texture_dcc_meta(&plain), Err(metaclear::name::EXTENT_UNPROVEN));
    // Another swizzle mode (64KB_S_X): addrlib asserts a render-target-optimized mode for DCC; refused by name.
    assert_eq!(texture_dcc_meta(&texture_spec(&w(25, on)).unwrap()), Err(metaclear::name::EXTENT_UNPROVEN));
    // Not pipe aligned: the block is Min(data block, 12) = the same 4 KiB, so the same size.
    assert_eq!(texture_dcc_meta(&texture_spec(&w(27, DCC_ENABLE)).unwrap()), Ok((0x10ea_7f80_00, 0x48000)));
    // The 4 KiB R_X mode (23) has the same metadata block.
    assert_eq!(texture_dcc_meta(&texture_spec(&w(23, on)).unwrap()).map(|m| m.1), Ok(0x48000));
    // Two levels (MAX_MIP 1, LAST_LEVEL 1): level 1 (1920x1080) adds 4 x 5 blocks of 4 KiB.
    let mut levels = w(27, on);
    levels[5] = 1 << 4;
    levels[3] |= 1 << 16;
    assert_eq!(texture_dcc_meta(&texture_spec(&levels).unwrap()), Ok((0x10ea_7f80_00, 0x48000 + 0x14000)));
    // A last level past a resource that names no chain (MAX_MIP 0) does not prove the chain.
    let mut open = w(27, on);
    open[3] |= 1 << 16;
    assert_eq!(texture_dcc_meta(&texture_spec(&open).unwrap()), Err(metaclear::name::EXTENT_UNPROVEN));
    // The game's own chain: 1920x1080 RGBA16F of four levels is 0x1d000 bytes of DCC.
    let mut chain = words(27, on, 1920, 1080);
    chain[5] = 3 << 4;
    chain[3] |= 3 << 16;
    assert_eq!(texture_dcc_meta(&texture_spec(&chain).unwrap()).map(|m| m.1), Ok(0x1d000));
    // A view that starts above level 0 names the same allocation (WIDTH and HEIGHT are of mip 0, the Meta Data Address is the allocation's: covdesc2t2 R24):
    // the extent of the same chain, from the same address; and with no MAX_MIP the resource's levels are not proven by the view.
    let mut view = chain;
    view[3] |= 1 << 12;
    assert_eq!(texture_dcc_meta(&texture_spec(&view).unwrap()), texture_dcc_meta(&texture_spec(&chain).unwrap()));
    assert_eq!(texture_dcc_meta(&texture_spec(&view).unwrap()).map(|m| m.1), Ok(0x1d000));
    let mut open_view = view;
    open_view[5] = 0;
    assert_eq!(texture_dcc_meta(&texture_spec(&open_view).unwrap()), Err(metaclear::name::EXTENT_UNPROVEN));
    // The saved layout's DCC extent agrees for the view above level 0 and the one of level 0.
    let (desc, samples) = saved_texture_layout(&Tsharp::decode(&view)).unwrap();
    assert_eq!(saved_texture_dcc(&Tsharp::decode(&view), desc, samples), Ok(0x1d000));
    // A 2D array of two slices repeats the metadata for each slice.
    let mut array = w(27, on);
    array[3] = (array[3] & 0x0fff_ffff) | (13 << 28);
    array[4] = 1;
    assert_eq!(texture_dcc_meta(&texture_spec(&array).unwrap()).map(|m| m.1), Ok(2 * 0x48000));
    // A cube is six slices of a 2D resource.
    let mut cube = words(27, on, 1024, 1024);
    cube[3] = (cube[3] & 0x0fff_ffff) | (11 << 28);
    cube[4] = 5;
    assert_eq!(texture_dcc_meta(&texture_spec(&cube).unwrap()).map(|m| m.1), Ok(6 * 2 * 0x1000 * 4));
    // A volume's DCC has its own thick block rule: not sized.
    let mut volume = words(9, on, 64, 64);
    volume[3] = (volume[3] & 0x0fff_ffff) | (10 << 28);
    volume[4] = 3;
    if let Ok(v) = texture_spec(&volume) {
        assert_eq!(texture_dcc_meta(&v), Err(metaclear::name::EXTENT_UNPROVEN));
    }
}

#[test]
fn a_storage_view_reads_the_base_level_only() {
    // A UAV T# of one level of a four level 8192x128 RGBA16F chain whose LAST_LEVEL (4) is past the chain (MAX_MIP 3): the
    // words the game's mip-chain compute programs bind (resource level 0, perf mod 7).
    let w = [0x10f4_8600, 0xc470_0000, 0x001f_c7ff, 0x91b4_1fac, 0, 0x0070_0030, 0, 0];
    // As a sampled view the range reaches past the chain: the view ends at MAX_MIP (covdesc2t R8a), levels 1..=3.
    let sampled = texture_spec(&w).unwrap();
    assert_eq!((sampled.levels, sampled.base_level, sampled.view_levels, sampled.t.last_level), (4, 1, 3, 3));
    // As a storage view only BASE_LEVEL is read: one level, the chain is the T#'s four.
    let s = texture_spec_view(&w, false, ImageUses::default(), true).unwrap();
    assert_eq!((s.levels, s.base_level, s.view_levels, s.t.last_level), (4, 1, 1, 1));
    // A base level past the chain is the chain's last level; a chain longer than the size allows is the size's chain (covdesc2t2 R8b).
    let mut out = w;
    out[3] = (out[3] & !(0xf << 12)) | (4 << 12);
    let o = texture_spec_view(&out, false, ImageUses::default(), true).unwrap();
    assert_eq!((o.levels, o.base_level, o.view_levels), (4, 3, 1));
    let mut long = w;
    long[5] = (long[5] & !(0xf << 4)) | (14 << 4);
    let l = texture_spec_view(&long, false, ImageUses::default(), true).unwrap();
    assert_eq!((l.levels, l.base_level, l.view_levels), (14, 1, 1));
    // A sampled view of the same words clamps the same way.
    let mut base_past = w;
    base_past[3] = (base_past[3] & !(0xf << 12)) | (4 << 12);
    let b = texture_spec_view(&base_past, false, ImageUses::default(), false).unwrap();
    assert_eq!((b.levels, b.base_level, b.view_levels), (4, 3, 1));
}

#[test]
fn a_square_array_of_six_layers_or_more_is_cube_compatible() {
    let plan = |width: u32, height: u32, layers: u32, volume: bool, depth: u32, cube: bool| Plan {
        base: 0x1000_0000,
        format: vk::Format::D32_SFLOAT,
        width,
        height,
        levels: 1,
        layers,
        sw_mode: 0,
        cube,
        volume,
        depth,
        made: Made::Depth,
        layout: Err(Refusal::ThickUnmodeled),
        slice_extent: None,
        start_hole: None,
        stencil_hole: false,
        depth_layout: None,
        stencil_plane: None,
        view: None,
        dcc_saved: false,
        dcc_clear: None,
        skip_layers: 0,
        samples: 1,
        locations: false,
    };
    // Vulkan: CUBE_COMPATIBLE needs a 2D image, equal width and height, six layers or more.
    assert!(cube_compatible(&plan(1024, 1024, 6, false, 1, false)));
    assert!(cube_compatible(&plan(512, 512, 12, false, 1, false)));
    assert!(!cube_compatible(&plan(1024, 1024, 5, false, 1, false)));
    assert!(!cube_compatible(&plan(1024, 512, 6, false, 1, false)));
    assert!(!cube_compatible(&plan(64, 64, 1, true, 64, false)));
    // A cube T# made it: as before.
    assert!(cube_compatible(&plan(64, 64, 6, false, 1, true)));
}

/// A texture made by a store-only view does not name `texture_dcc` for the storing command; a made-by-read one, and every other
/// hole name, keep theirs.
#[test]
fn a_store_only_view_does_not_own_the_dcc_start_hole_of_the_image_it_makes() {
    let names = || vec![name::TEXTURE_DCC.to_string(), hole::READ_BEFORE_WRITE.to_string()];
    assert_eq!(defer_dcc_hole(names(), false), names());
    assert_eq!(defer_dcc_hole(names(), true), vec![hole::READ_BEFORE_WRITE.to_string()]);
    assert!(defer_dcc_hole(vec![name::TEXTURE_DCC.to_string()], true).is_empty());
}

/// The border colour mapping of a use (`border_map`): only an opaque black S# border (type 1, S# word 3 bits 31:30) under a T# whose
/// DST_SEL is not the identity (0xfac) needs one, and it is exactly the view's DST_SEL and sRGB-ness; two views with different DST_SELs
/// are two mappings (two sampler objects), the same DST_SEL on two formats of different encoding likewise.
#[test]
fn a_border_mapping_is_the_views_own_and_only_for_an_opaque_black_border() {
    // The device report is made up false for this test (a device with `borderColorSwizzleFromImage` needs no mapping).
    let _device = crate::mem::test_state::device_report::set_border_from_image(false);
    let s = |border: u32| [5, 0, 0, border << 30];
    let t = |dst: u32, format: u32| [0x1000, format << 20, 0, (9 << 28) | dst, 0, 0, 0, 0];
    assert_eq!(border_map(&s(1), &t(0xfac, 0)), None);
    assert_eq!(border_map(&s(1), &t(0x1a4, 0)), Some((0x1a4, false)));
    assert_ne!(border_map(&s(1), &t(0x1a4, 0)), border_map(&s(1), &t(0x5a4, 0)));
    for border in [0, 2] {
        assert_eq!(border_map(&s(border), &t(0x1a4, 0)), None, "border {border}");
    }
    // The custom border (type 3) is the colour of the border colour table where an axis clamps to its border (S# word 0 = 5 here): it takes the view's own
    // mapping as the opaque black one does (covdesc2s3); with no such axis the colour is never read and nothing is mapped.
    assert_eq!(border_map(&s(3), &t(0x1a4, 0)), Some((0x1a4, false)));
    assert_eq!(border_map(&[0, 0, 0, 3 << 30], &t(0x1a4, 0)), None);
}

/// A device that offers `borderColorSwizzleFromImage` (the report is made up true): the implementation reads the view's own mapping, so an
/// opaque black border under a swizzled view needs no mapping on the sampler (`border_map`'s rule, stated at its definition and at
/// `vk::border_color_swizzle_from_image`). Everything else `border_map` answers is the same as without it: the integer class is not about
/// components, so an integer view still takes it. (The made-up false report is the must-change-nothing case: today's answers, above.)
#[test]
fn a_device_that_reads_the_views_border_mapping_needs_no_sampler_mapping() {
    let s = |border: u32, mode: u32| [mode | mode << 3 | mode << 6, 0, 0, border << 30];
    let t = |dst: u32, format: u32| [0x1000, format << 20, 0, (9 << 28) | dst, 0, 0, 0, 0];
    let (r8_uint, r8_unorm) = (5, 1);
    {
        let _device = crate::mem::test_state::device_report::set_border_from_image(false);
        assert_eq!(border_map(&s(1, 2), &t(0x1a4, r8_unorm)), Some((0x1a4, false)));
    }
    let _device = crate::mem::test_state::device_report::set_border_from_image(true);
    assert_eq!(border_map(&s(1, 2), &t(0x1a4, r8_unorm)), None, "the device reads the view's mapping");
    assert_eq!(border_map(&s(1, 2), &t(0xfac, r8_unorm)), None);
    assert_eq!(border_map(&s(1, 6), &t(0x1a4, r8_uint)), Some((0xfac | BORDER_INT, false)), "the integer class stays");
    assert_eq!(border_map(&s(0, 6), &t(0x1a4, r8_uint)), Some((0xfac | BORDER_INT, false)));
    assert_eq!(border_check(&s(3, 6), &t(0x1a4, r8_unorm)), Err(name::SAMPLER_BORDER_CUSTOM_MAPPED), "a custom border is named whatever the device reads");
}

/// The integer class of a border (`border_map`, Vulkan "Instruction/Format/Sampler/Image View Validation": an INT `borderColor` goes with integer
/// formats, a FLOAT one with the others): an integer view of an S# that addresses with its border takes the INT forms whatever its DST_SEL and
/// whichever of the three predefined colours the S# states; an S# that does not address with its border, and a float view, are as before. A
/// custom border (type 3) under a view that remaps or reclasses it is `border_check`'s named refusal.
#[test]
fn an_integer_view_takes_the_int_border_class_and_a_custom_border_under_a_remapping_view_is_named() {
    // The device report is made up false for this test (a device with `borderColorSwizzleFromImage` needs no mapping).
    let _device = crate::mem::test_state::device_report::set_border_from_image(false);
    let s = |border: u32, mode: u32| [mode | mode << 3 | mode << 6, 0, 0, border << 30];
    let t = |dst: u32, format: u32| [0x1000, format << 20, 0, (9 << 28) | dst, 0, 0, 0, 0];
    let (r8_uint, r8_unorm) = (5, 1);
    for border in 0..3 {
        assert_eq!(border_map(&s(border, 6), &t(0xfac, r8_uint)), Some((0xfac | BORDER_INT, false)), "border {border}");
        assert_eq!(border_map(&s(border, 2), &t(0xfac, r8_uint)), None, "no border addressing: the class is not read");
        assert_eq!(border_map(&s(border, 6), &t(0xfac, r8_unorm)), None, "a float view");
    }
    // Opaque black under a swizzled integer view: the component mapping and the class together; without border addressing the mapping alone.
    assert_eq!(border_map(&s(1, 6), &t(0x1a4, r8_uint)), Some((0x1a4 | BORDER_INT, false)));
    assert_eq!(border_map(&s(1, 2), &t(0x1a4, r8_uint)), Some((0x1a4, false)));
    assert_eq!(border_map(&s(0, 6), &t(0x1a4, r8_uint)), Some((0xfac | BORDER_INT, false)), "transparent black needs no component mapping");
    assert_ne!(crate::gpu::native_frame::bindless::Key::ssharp(&s(0, 6), false, border_map(&s(0, 6), &t(0xfac, r8_uint))), crate::gpu::native_frame::bindless::Key::ssharp(&s(0, 6), false, None));
    // Custom border: refused at the use when the view is not the identity or is an integer format; the identity float view is the plain case.
    assert_eq!(border_check(&s(3, 6), &t(0x1a4, r8_unorm)), Err(name::SAMPLER_BORDER_CUSTOM_MAPPED));
    assert_eq!(border_check(&s(3, 6), &t(0xfac, r8_uint)), Err(name::SAMPLER_BORDER_CUSTOM_MAPPED));
    assert_eq!(border_check(&s(3, 6), &t(0xfac, r8_unorm)), Ok(None));
    assert_eq!(border_check(&s(1, 6), &t(0x1a4, r8_unorm)), Ok(Some((0x1a4, false))));
    // Custom border whose table entry the caller proved (`BorderTable::Colour`): the view's own mapping and class, as for the opaque black one.
    assert_eq!(border_check_proven(&s(3, 6), &t(0x1a4, r8_unorm)), Some((0x1a4, false)));
    assert_eq!(border_check_proven(&s(3, 6), &t(0xfac, r8_uint)), Some((0xfac | BORDER_INT, false)));
    assert_eq!(border_check_proven(&s(3, 6), &t(0xfac, r8_unorm)), None);
    assert_eq!(border_check_proven(&s(3, 2), &t(0x1a4, r8_unorm)), None, "no clamp-to-border axis: the colour is never read");
    assert!(uses_border(&s(0, 6)) && !uses_border(&s(0, 2)) && uses_border(&[2 << 3 | 6 << 6, 0, 0, 0]));
}

/// Every S# clamp mode (RDNA2 ISA Table 46: 0 Wrap, 1 Mirror, 2 ClampLastTexel, 3 MirrorOnceLastTexel, 4 ClampHalfBorder, 5
/// MirrorOnceHalfBorder, 6 ClampBorder, 7 MirrorOnceBorder), on each of the three axes alone: the modes 4 to 7 read the border colour, so an
/// integer view takes the INT border class under each of them (the gate is not `CLAMP_TO_BORDER` alone), the modes 0 to 3 never do.
#[test]
fn every_clamp_mode_that_reads_the_border_takes_the_int_class() {
    let t = |dst: u32, format: u32| [0x1000, format << 20, 0, (9 << 28) | dst, 0, 0, 0, 0];
    let (r8_uint, r8_unorm) = (5, 1);
    for mode in 0u32..8 {
        let reads = mode >= 4;
        for axis in 0..3 {
            for border in 0u32..3 {
                let s = [mode << (3 * axis), 0, 0, border << 30];
                assert_eq!(uses_border(&s), reads, "mode {mode} on axis {axis}");
                let want = if reads { Some((0xfac | BORDER_INT, false)) } else { None };
                // (Opaque black needs its component mapping only under a view that is not the identity.)
                assert_eq!(border_map(&s, &t(0xfac, r8_uint)), want, "mode {mode} axis {axis} border {border}");
                assert_eq!(border_map(&s, &t(0xfac, r8_unorm)), None, "a float view reads the FLOAT class: no key change");
                // The custom border under an integer view is the named refusal for every mode, whether or not it reads the border.
                assert_eq!(border_check(&[s[0], 0, 0, 3 << 30], &t(0xfac, r8_uint)), Err(name::SAMPLER_BORDER_CUSTOM_MAPPED));
            }
        }
    }
    // A mix of axes: any one axis reading the border is enough.
    assert!(uses_border(&[2 | 1 << 3 | 7 << 6, 0, 0, 0]) && !uses_border(&[3 | 1 << 3 | 2 << 6, 0, 0, 0]));
}

#[test]
fn the_zero_texel_is_exact_only_for_an_uncompressed_four_component_format_and_a_view_with_no_constant_one() {
    use vk::Format as F;
    for f in [F::R8G8B8A8_UNORM, F::R8G8B8A8_SRGB, F::B8G8R8A8_UNORM, F::A2B10G10R10_UNORM_PACK32, F::R16G16B16A16_SFLOAT, F::R32G32B32A32_UINT, F::R4G4B4A4_UNORM_PACK16] {
        assert!(prt_zero_exact(f), "{f:?}");
    }
    // A block-compressed zero block decodes to a colour of its own; fewer than four components return a constant alpha; depth is not a texel.
    for f in [F::BC1_RGBA_UNORM_BLOCK, F::BC3_UNORM_BLOCK, F::BC7_UNORM_BLOCK, F::BC4_UNORM_BLOCK, F::R8_UNORM, F::R8G8_UNORM, F::R16_SFLOAT, F::R5G6B5_UNORM_PACK16, F::B10G11R11_UFLOAT_PACK32, F::D32_SFLOAT, F::UNDEFINED] {
        assert!(!prt_zero_exact(f), "{f:?}");
    }
    let m = |r, g, b, a| vk::ComponentMapping { r, g, b, a };
    use vk::ComponentSwizzle as C;
    assert!(prt_view_ok(&m(C::R, C::G, C::B, C::A)));
    assert!(prt_view_ok(&m(C::A, C::ZERO, C::B, C::R)), "a selector of zero or of an image component keeps the zero");
    assert!(!prt_view_ok(&m(C::R, C::G, C::B, C::ONE)), "a constant one is 1 whatever the memory holds");
}

// ---------------------------------------------------------------------------------------------
// Round R5 (coverage rows desc-*, fmt-*, tex-*, mem-*, proof-* of the T# decode): each test names the rows it exercises.
// ---------------------------------------------------------------------------------------------

/// A T# of the base word `w` with FORMAT (w1 bits 28:20) set to `id`.
fn with_format(id: u32) -> [u32; 8] {
    with(1, (good()[1] & !(0x1ff << 20)) | (id << 20))
}

/// desc-0158 (T# w2 bit 31 RESOURCE_LEVEL = 0): the census counts it by name, per frame, and nothing is refused for it. Both values
/// of the bit decode the same; the counts are kept only when the census tool asked (`census_counts_on`), and restart each frame.
#[test]
fn r5_resource_level_zero_is_counted_by_name_and_refuses_nothing() {
    if !crate::mem::test_state::isolated(concat!(module_path!(), "::r5_resource_level_zero_is_counted_by_name_and_refuses_nothing")) {
        return;
    }
    let mut s = NativeImages::<ImageCensusOnly>::with_diagnostics();
    let (one, zero) = (good(), with_level(good(), 0));
    assert_eq!(one[2] >> 31, 1);
    assert_eq!(zero[2] >> 31, 0);
    let named = |s: &NativeImages<ImageCensusOnly>| s.census_names().into_iter().collect::<std::collections::BTreeMap<_, _>>();
    assert_eq!(named(&s)[name::NOTED_T_RESOURCE_LEVEL_0], 0);
    for w in [one, zero, zero, one, zero] {
        assert!(s.survey_texture(&w, false, ImageUses::default()).is_empty(), "no refusal for either value of the bit");
    }
    // A refused T# is still a use of the T#: counted, and its own refusal is named as before.
    assert_eq!(s.survey_texture(&with_level(with(6, 1 << 12), 0), false, ImageUses::default()), vec![name::TEXTURE_WORDS]);
    let n = named(&s);
    assert_eq!((n[name::NOTED_T_RESOURCE_LEVEL_0], n[name::NOTED_T_USES]), (4, 6));
    // All of them were met outside a command (no `set_command` yet): one distinct command number, and the frame's text lists the commands.
    assert_eq!(n[name::NOTED_T_RESOURCE_LEVEL_0_COMMANDS], 1);
    assert!(s.fill_notes().iter().any(|l| l.starts_with("t_resource_level_0 commands")));
    s.set_command(77);
    assert!(s.survey_texture(&zero, false, ImageUses::default()).is_empty());
    assert_eq!(named(&s)[name::NOTED_T_RESOURCE_LEVEL_0_COMMANDS], 2);
    // The decode is the same for both values (what the title's pictures rest on): `resource_level_bit_does_not_change_the_decode`.
    let (a, b) = (texture_spec(&one).unwrap(), texture_spec(&zero).unwrap());
    assert_eq!((a.format, a.dim, a.levels, a.layers, a.t.width, a.t.height), (b.format, b.dim, b.levels, b.layers, b.t.width, b.t.height));
}

/// fmt-0002..fmt-0321 sampled and storage rows with `texture_format_unmapped`, tex-0002..tex-0159 file format codes, desc-0009 (id 0) and
/// desc-0020 (the 9-bit ids neither Mesa's GFX10_FORMAT nor ISA Table 47 define): an id with no Vulkan format here is refused by name for a
/// sampled view and for a storage view, never given a stand-in format.
#[test]
fn r5_a_format_id_without_a_vulkan_format_is_refused_by_name_for_sampled_and_storage_views() {
    // The ids the rows name (92 ids, the ten of the native map `vkformat` (44, 45, 48, 49, 51, 55, 134, 135, 136, 137) aside; the storage rows add the sRGB and block formats, which refuse at the device: `image_create_failed`).
    const NAMED: [u32; 92] = [
        0, 3, 4, 9, 10, 16, 17, 25, 26, 30, 31, 32, 33, 34, 35, 37, 38, 39, 40, 41, 42, 43, 46, 47, 52, 53, 58, 59, 67, 68, 72, 73, 74, 131,
        138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 265, 266,
        267, 268, 269, 270, 271, 272, 273, 274, 275, 276, 277, 278, 279, 280, 281, 282, 283, 284, 285, 286, 287, 288, 289, 290, 291, 292,
    ];
    let undefined = (78..=127).chain([155]).chain(183..=264).chain(293..=511);
    let mut n = 0;
    for id in NAMED.iter().copied().chain(undefined) {
        n += 1;
        assert!(format_table::base_format(id as u16).is_none(), "format {id} has a Vulkan format");
        let w = with_format(id);
        assert_eq!(texture_spec(&w).unwrap_err(), name::TEXTURE_FORMAT, "sampled, format {id}");
        let store = ImageUses { store: true, forms: envelope::F_STORE, ..Default::default() };
        assert_eq!(texture_spec_view(&w, false, store, true).unwrap_err(), name::TEXTURE_FORMAT, "storage, format {id}");
    }
    assert_eq!(n, 92 + 352);
    // The ten the native map has (`vkformat`: 2_10_10_10 SNORM and SINT, 1_5_5_5, 5_5_5_1, 4_4_4_4, 4_4, 10_10_10_2 UNORM, SNORM, UINT and SINT) are still refused, by their
    // own name, on a device that reports none of their formats; a device that offers them maps them (`the_new_texture_formats_decode_and_clear_in_the_formats_own_order`).
    super::super::tsharp::vkformat::made_up_device(Some((true, std::collections::HashMap::new())));
    for id in [44u32, 45, 48, 49, 51, 55, 134, 135, 136, 137] {
        let store = ImageUses { store: true, forms: envelope::F_STORE, ..Default::default() };
        assert_eq!(texture_spec(&with_format(id)).unwrap_err(), name::TEXTURE_FORMAT_NOT_OFFERED, "sampled, format {id}");
        assert_eq!(texture_spec_view(&with_format(id), false, store, true).unwrap_err(), name::TEXTURE_FORMAT_NOT_OFFERED, "storage, format {id}");
    }
    super::super::tsharp::vkformat::made_up_device(None);
    // A device that offers R4G4 maps T# 4_4 as it: stored x is the low nibble, which is Vulkan G, so `chan` is [1, 0, 2, 3].
    let r4g4 = texture_spec(&with_format(137)).unwrap();
    assert_eq!((r4g4.format, r4g4.chan), (vk::Format::R4G4_UNORM_PACK8, [1, 0, 2, 3]));
    // Must change nothing: the formats the game uses still map (the title's T#s of `TITLE_ASSETS` decode to their Vulkan formats).
    assert_eq!(texture_spec(&with_format(56)).unwrap().format, vk::Format::R8G8B8A8_UNORM);
    assert!(texture_spec(&with_format(169)).is_ok());
}

/// desc-0021 (w1 bit 29, above the FORMAT field), fmt-0416 (the same bit), desc-0029 (DST_SEL values 2 and 3 in any of the four selects).
#[test]
fn r5_format_bit_29_and_undefined_dst_sel_values_are_refused_by_name() {
    // (covdesc2t R3: w1 bit 29 is read and ignored with a census line; R5: DST_SEL 2 is SQ_SEL_N_BC_1, one except a border texel.)
    let w = with(1, good()[1] | (1 << 29));
    assert_eq!(unread_field(&w), None);
    assert!(texture_spec(&w).is_ok());
    for pos in 0..4 {
        // The values the ISA defines (0 zero, 1 one, 4..7 X Y Z W), 2 (N_BC_1, one) and 3 (RESERVED_1, one: covdesc2t2) all map in the same place.
        for v in 0u32..8 {
            let dst = (good()[3] & !(0x7 << (3 * pos))) | (v << (3 * pos));
            assert!(texture_spec(&with(3, dst)).is_ok(), "select {pos} = {v}");
        }
    }
}

/// desc-0031 (BASE_LEVEL > LAST_LEVEL, LAST_LEVEL >= the resource's levels, a chain longer than the size allows), mem-0122, proof-0171: covdesc2t2 gives each a view.
#[test]
fn r5_a_mip_range_outside_the_chain_has_a_clamped_view() {
    let r = |base: u32, last: u32, max_mip: u32| {
        let mut w = good();
        w[3] = (w[3] & !(0xff << 12)) | (base << 12) | (last << 16);
        w[5] = max_mip << 4;
        texture_spec(&w)
    };
    // 64 x 32: the size allows 7 levels.
    assert!(r(0, 6, 6).is_ok() && r(2, 4, 6).is_ok() && r(3, 3, 0).is_ok());
    let one = r(3, 2, 6).unwrap();
    assert_eq!((one.t.base_level, one.t.last_level), (3, 3), "base above last is the one level BASE_LEVEL");
    // (covdesc2t R8a: a LAST_LEVEL past a named chain ends the view at MAX_MIP: `last_level_past_the_chain_clamps_and_backwards_ranges_stay_named`.)
    assert_eq!(r(0, 3, 1).unwrap().t.last_level, 1, "last past the resource's levels ends the view at MAX_MIP");
    let past = r(2, 3, 1).unwrap();
    assert_eq!((past.levels, past.t.base_level, past.t.last_level), (2, 1, 1), "base past the resource's levels is the chain's last level");
    let long = r(0, 6, 7).unwrap();
    assert_eq!((long.levels, long.t.last_level), (7, 6), "a chain of 8 levels in 64 texels is the size's 7");
    let none = r(0, 7, 0).unwrap();
    assert_eq!((none.levels, none.t.last_level), (7, 6), "no MAX_MIP: the view's last level is clamped into the size's chain");
}

/// desc-0032, desc-0049, mem-0069, mem-0073, mem-0076 (covdesc2t R6): T# types 8 (1D) and 12 (1D array) are the 2D image (2D array) of height 1 in a swizzle mode
/// of the 1D mask (linear, 64 KiB Z_X, 64 KiB R_X: `Gfx10Rsrc1dSwModeMask`), whatever LAST_LEVEL and HEIGHT hold; another mode is `texture_1d_layout_unmodeled`.
/// The MSAA types 14 and 15 are taken (`msaaimg`) when LAST_LEVEL, the log2 of the sample count, is 1, 2 or 3, and
/// named `texture_msaa_range_unmodeled` for every other value.
#[test]
fn r5_one_d_types_are_the_height_one_image_and_msaa_types_are_refused_by_their_last_level() {
    for (ty, dim) in [(8u32, Dim::D2), (12, Dim::D2Array)] {
        for sw in 0..32u32 {
            let mut w = good();
            w[3] = (good()[3] & !(0xf << 28) & !(0x1f << 20)) | (ty << 28) | (sw << 20);
            // A HEIGHT that is not 1 is not read by a 1D access.
            w[2] = 15 | (200 << 14) | (1 << 31);
            w[4] = 1;
            match texture_spec(&w) {
                Ok(s) => {
                    assert!(matches!(sw, 0 | 24 | 27), "type {ty} mode {sw}");
                    assert_eq!((s.dim, s.t.height, s.desc.height), (dim, 1, 1), "type {ty} mode {sw}");
                    assert_eq!(s.layers, if ty == 12 { 2 } else { 1 });
                }
                Err(e) => assert!(!matches!(sw, 0 | 24 | 27) && e == name::TEXTURE_1D_LAYOUT, "type {ty} mode {sw}: {e}"),
            }
        }
    }
    for ty in [14u32, 15] {
        for last in 0..16u32 {
            let mut w = with(3, (good()[3] & !(0xf << 28) & !(0xf << 16)) | (ty << 28) | (last << 16));
            w[5] = last << 4;
            match texture_spec(&w) {
                Ok(s) => assert!((1..=3).contains(&last) && s.samples == 1 << last, "type {ty} last {last}"),
                Err(e) => assert!(!(1..=3).contains(&last) && e == name::TEXTURE_MSAA_RANGE, "type {ty} last {last}: {e}"),
            }
        }
    }
    // Must change nothing: types 9, 10, 11 and 13 are still the 2D, 3D, cube and 2D-array views.
    for (ty, dim) in [(9u32, Dim::D2), (13, Dim::D2Array)] {
        let mut w = with(3, (good()[3] & !(0xf << 28)) | (ty << 28));
        w[4] = 1;
        assert_eq!(texture_spec(&w).unwrap().dim, dim);
    }
}

/// desc-0042, desc-0048, a 3D T# is a volume in a mode of the 3D mask (every level laid out), no block format.
#[test]
fn r5_a_3d_t_sharp_is_refused_by_name_unless_it_is_the_modelled_volume() {
    let vol = volume_of(0x1000_0000, (8, 8, 8), 56);
    assert_eq!(texture_spec(&vol).unwrap().dim, Dim::D3);
    for mode in (0..32u32).filter(|m| !crate::gpu::native_frame::detile::volume_mode(*m)) {
        let mut w = vol;
        w[3] = (w[3] & !(0x1f << 20)) | (mode << 20);
        assert_eq!(texture_spec(&w).unwrap_err(), name::TEXTURE_3D_MODE, "mode {mode}");
    }
    // Every level of the volume is laid out: MAX_MIP, a view of level 1 and a LAST_LEVEL of 1 are accepted (an 8x8x8 volume has 4 levels).
    let mut mips = vol;
    mips[5] = 1 << 4;
    assert_eq!(texture_spec(&mips).unwrap().levels, 2, "MAX_MIP 1");
    let mut full = vol;
    full[5] = 3 << 4;
    assert_eq!(texture_spec(&full).unwrap().levels, 4, "MAX_MIP 3: the whole chain of an 8x8x8 volume");
    let mut beyond = vol;
    beyond[5] = 4 << 4;
    assert_eq!(texture_spec(&beyond).unwrap().levels, 4, "MAX_MIP 4: past the chain is the chain (covdesc2t2 R8b)");
    let mut base = vol;
    base[3] |= 1 << 12;
    base[3] |= 1 << 16;
    let s = texture_spec(&base).unwrap();
    assert_eq!((s.base_level, s.view_levels, s.levels), (1, 1, 2), "BASE_LEVEL 1");
    let mut last = vol;
    last[3] |= 1 << 16;
    assert_eq!((texture_spec(&last).unwrap().view_levels, texture_spec(&last).unwrap().levels), (2, 2), "LAST_LEVEL 1");
    let mut backwards = vol;
    backwards[3] |= 1 << 12;
    let b = texture_spec(&backwards).unwrap();
    assert_eq!((b.base_level, b.view_levels, b.levels), (1, 1, 2), "BASE_LEVEL 1, LAST_LEVEL 0 is the one level BASE_LEVEL (covdesc2t2 R8b)");
    assert_eq!(texture_spec(&volume_of(0x1000_0000, (8, 8, 8), 169)).unwrap_err(), name::TEXTURE_3D_MIPS, "block format");
}

/// desc-0052, 0053, 0055, 0057, 0059, 0065, 0066: every bit of the T# gaps and unread fields refuses by the field's name (w4 bit 13
/// PITCH_MSB, w4 bits 15:14 and 31:29, w5 bits 3:0 ARRAY_PITCH, w5 bits 19:8 MIN_LOD_WARN, w5 bits 30:27, w5 bit 31 BIG_PAGE).
/// desc-0072 (changed by covdesc R8: w6 bits 31:15 and w7 are not read with COMPRESSION_EN clear). desc-0077: with COMPRESSION_EN set the DCC fields of w6 bits
/// 23:15 and all of w7 are read (the ISA's Table 45 names them), and w6 bits 14:10 refuse either way.
#[test]
fn r5_every_unread_t_sharp_bit_refuses_by_the_name_of_its_field() {
    let n = |i: usize, bit: u32| unread_field(&with(i, 1 << bit)).map(|f| f.0);
    // (covdesc2t R3: w4 bits 15:14 and 31:29, w5 bits 19:8 MIN_LOD_WARN, 30:27, 31 BIG_PAGE and the ARRAY_PITCH of a 2D T# are read and ignored with a census
    // line, `r3_every_inert_t_sharp_bit_is_read_and_counted`; w4 bit 13 PITCH_MSB of a non-linear T# and w5 bits 23, 24 and 26 still refuse.)
    assert_eq!(n(4, 13), Some("w4_gap"));
    for b in [14, 15, 29, 30, 31] {
        assert_eq!(n(4, b), None, "w4 bit {b}");
    }
    for b in (8..20).chain(27..32).chain(0..4) {
        assert_eq!(n(5, b), None, "w5 bit {b}");
        assert!(texture_spec(&with(5, 1 << b)).is_ok());
    }
    for b in [23, 24, 26] {
        assert_eq!(n(5, b), Some("w5_upper"), "w5 bit {b}");
        assert_eq!(texture_spec(&with(5, 1 << b)).unwrap_err(), name::TEXTURE_WORDS);
    }
    // Without COMPRESSION_EN: w6 bits 14:10 and bit 20 (WRITE_COMPRESS_ENABLE) refuse; the other bits of 31:15 and all of w7 are the DCC fields and
    // are not read (covdesc R8, COVDESC-0023: `r8_the_dcc_fields_are_not_read_with_compression_clear`).
    for b in (10..15).chain([20]) {
        assert_eq!(n(6, b), Some("w6"), "w6 bit {b}");
    }
    // With COMPRESSION_EN: bits 31:15 of w6 and all of w7 are the DCC fields and are read; w6 bits 14:10 still refuse.
    let dcc = |i: usize, bit: u32| {
        let mut w = good();
        w[6] = DCC_ENABLE;
        w[i] |= 1 << bit;
        unread_field(&w).map(|f| f.0)
    };
    for b in (15..32).filter(|b| *b != 21) {
        assert_eq!(dcc(6, b), None, "w6 bit {b} with compression");
    }
    for b in 0..32 {
        assert_eq!(dcc(7, b), None, "w7 bit {b} with compression");
    }
    for b in 10..15 {
        assert_eq!(dcc(6, b), Some("w6"), "w6 bit {b} with compression");
    }
}

/// covdesc R8 (COVDESC-0023): w6 bits 31:15 and all of w7 are the DCC and compressed-write fields of RDNA2 ISA Table 45 (bits 207 to 255); Mesa writes
/// them only for a DCC surface. With COMPRESSION_EN clear every bit of them is read and ignored (no refusal, the decode of the T# is the one without
/// them); with it set they are read as before; w6 bits 14:10 refuse in both cases; a T# with them clear decodes as before.
#[test]
fn r8_the_dcc_fields_are_not_read_with_compression_clear() {
    for b in (15..32).filter(|b| *b != 21 && *b != 20) {
        let mut w = good();
        w[6] |= 1 << b;
        assert_eq!(unread_field(&w), None, "w6 bit {b}");
        assert_eq!(texture_spec(&w).map(|s| s.t.raw[6]), Ok(w[6]), "w6 bit {b}");
    }
    for b in 0..32 {
        let mut w = good();
        w[7] |= 1 << b;
        assert_eq!(unread_field(&w), None, "w7 bit {b}");
        assert!(texture_spec(&w).is_ok(), "w7 bit {b}");
    }
    // Everything but bit 20 at once, with the enable clear and set: no refusal.
    let dcc_fields = 0xffff_8000 & !DCC_ENABLE & !(1 << 20);
    for enable in [0, DCC_ENABLE] {
        let mut w = good();
        w[6] = enable | dcc_fields;
        w[7] = u32::MAX;
        assert_eq!(unread_field(&w), None, "enable {enable:#x}");
    }
    // Must change nothing: the bits that refuse still refuse, with the enable clear or set (bit 20, WRITE_COMPRESS_ENABLE, only with it clear:
    // `fixm5depth` names it where the enable is set), and the plain T# is as it was.
    for enable in [0, DCC_ENABLE] {
        for b in 10..15 {
            let mut w = good();
            w[6] = enable | 1 << b | dcc_fields;
            w[7] = u32::MAX;
            assert_eq!(unread_field(&w).map(|f| f.0), Some("w6"), "w6 bit {b} enable {enable:#x}");
        }
        let mut w = good();
        w[6] = enable | 1 << 20;
        assert_eq!(unread_field(&w).map(|f| f.0), if enable == 0 { Some("w6") } else { None }, "bit 20 enable {enable:#x}");
    }
    assert_eq!(unread_field(&good()), None);
}

/// proof-0168, mem-0124, desc: a 2D T# read in the plain and the array form by one draw is refused by name
/// (`a_2d_t_sharp_read_as_a_2d_array_is_a_one_layer_array` is the other half: each form alone maps).
#[test]
fn r5_a_2d_t_sharp_in_both_forms_is_refused_by_name() {
    let both = ImageUses { sample: true, array_form: true, plain_form: true, ..Default::default() };
    for storage in [false, true] {
        assert_eq!(texture_spec_view(&good(), false, both, storage).unwrap_err(), name::IMAGE_VIEW_FORMS_DIFFER, "storage {storage}");
    }
}

/// desc-0003 (BASE_ADDRESS 0), desc-0023, desc-0025, desc-0026 (w2 gap bits 13:12, 29:28, 30), desc-0044 (BC_SWIZZLE any nonzero value, 1..7),
/// desc-0061, desc-0062, desc-0064 (w5 bits 23, 24, 26), desc-0069 (w6 bit 10, also with COMPRESSION_EN), desc-0070 (w6 bits 14:11).
#[test]
fn r5_each_gap_and_reserved_bit_refuses_by_its_own_name() {
    assert_eq!(texture_spec(&with(0, 0)).unwrap_err(), name::TEXTURE_BASE);
    let f = |i: usize, bit: u32| unread_field(&with(i, good()[i] | (1 << bit))).map(|x| x.0);
    for b in [12, 13] {
        assert_eq!(f(2, b), Some("width_hi_gap"), "w2 bit {b}");
    }
    for b in [28, 29] {
        assert_eq!(f(2, b), Some("height_hi_gap"), "w2 bit {b}");
    }
    assert_eq!(f(2, 30), Some("w2_bit30"));
    for v in 1..8u32 {
        assert_eq!(unread_field(&with(3, good()[3] | (v << 25))).map(|x| x.0), Some("bc_swizzle"), "BC_SWIZZLE {v}");
    }
    for b in [23, 24, 26] {
        assert_eq!(f(5, b), Some("w5_upper"), "w5 bit {b}");
    }
    // w6 bit 10 and 14:11, with and without the compression enable.
    for dcc in [0, DCC_ENABLE] {
        for b in 10..15 {
            let mut w = good();
            w[6] = dcc | (1 << b);
            assert_eq!(unread_field(&w).map(|x| x.0), Some("w6"), "w6 bit {b} dcc {dcc:#x}");
            assert_eq!(texture_spec(&w).unwrap_err(), name::TEXTURE_WORDS);
        }
    }
    // Must change nothing: the bits the decode reads (the counter bank, perf_mod, LOD_HDW_CNT_EN) stay accepted.
    assert!(texture_spec(&with(6, 0x3ff)).is_ok());
    assert!(texture_spec(&with(5, (7 << 20) | (1 << 25))).is_ok());
}

/// A storage view keeps the identity component mapping, so a T# whose stored channels sit in other components of its Vulkan format
/// (5_5_5_1, 10_10_10_2, and the reversed fallbacks of 4_4_4_4 and 1_5_5_5) has no storage view that reads or writes them in the shader's
/// order: refused by name for every one of them; a sampled view of the same T# carries the order in its mapping; a format in the identity
/// order (the old table's, 2_10_10_10, 4_4_4_4 as A4B4G4R4) keeps its storage view.
#[test]
fn a_storage_view_of_a_format_with_another_channel_order_is_refused_by_name() {
    use super::super::tsharp::vkformat::made_up_device;
    made_up_device(None);
    for (id, order) in [(44u32, false), (45, false), (48, false), (49, false), (135, false), (137, false), (136, true), (134, true), (51, true), (55, true), (56, true), (50, true), (54, true)] {
        let s = texture_spec(&with_format(id)).unwrap();
        assert_eq!(s.chan == [0, 1, 2, 3], order, "format {id}");
        assert_eq!(storage_view_refusal(&s, true), (!order).then_some(name::TEXTURE_STORAGE_CHANNEL_ORDER), "format {id}");
        assert_eq!(storage_view_refusal(&s, false), None, "format {id}: a sampled view takes the order in its mapping");
    }
    // The fallbacks a device without the first candidate takes carry the reversed order, and are refused as storage too.
    made_up_device(Some((true, [(vk::Format::R4G4B4A4_UNORM_PACK16, vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR | vk::FormatFeatureFlags::TRANSFER_SRC | vk::FormatFeatureFlags::TRANSFER_DST)].into_iter().collect())));
    let s = texture_spec(&with_format(136)).unwrap();
    assert_eq!(storage_view_refusal(&s, true), Some(name::TEXTURE_STORAGE_CHANNEL_ORDER));
    made_up_device(None);
}


/// A multisampled T# (types 14 and 15, RDNA2 ISA image resource): 64x32 RGBA8, `1 << last` samples, mode 27, identity selectors.
fn msaa_words(ty: u32, last: u32, layers: u32) -> [u32; 8] {
    let mut w = good();
    w[3] = (good()[3] & 0xfff) | (last << 16) | (27 << 20) | (ty << 28);
    w[4] = layers.saturating_sub(1);
    // MAX_MIP is the log2 of the sample count too (what the open AMD drivers write: `msaaimg::samples_of_tsharp`).
    w[5] = last << 4;
    w
}

/// Types 14 and 15 are multisampled specs: one level, the sample count LAST_LEVEL's log2, the layout the fragment-plane layout of that count, and the
/// array form's layers are the T#'s. Every other value of the view fields is named, never a smaller count.
#[test]
fn a_multisampled_t_sharp_is_a_multisample_spec() {
    for (last, samples) in [(1u32, 2u32), (2, 4), (3, 8)] {
        let s = texture_spec(&msaa_words(14, last, 1)).unwrap();
        assert_eq!((s.dim, s.samples, s.levels, s.layers, s.view_levels, s.base_level), (Dim::D2Msaa, samples, 1, 1, 1, 0), "samples {samples}");
        let l = s.layout.as_ref().unwrap();
        assert_eq!((l.msaa.as_ref().unwrap().frags, l.mips.len()), (samples, 1));
        let a = texture_spec(&msaa_words(15, last, 3)).unwrap();
        assert_eq!((a.dim, a.samples, a.layers, a.view_layers), (Dim::D2MsaaArray, samples, 3, 3));
        assert_eq!(a.layout.as_ref().unwrap().slice_size, l.slice_size);
        // The family a surface is held under says the count: another count is another layout of the memory.
        assert_ne!(family_of_spec(&s), family_of_spec(&texture_spec(&good()).unwrap()));
        assert_eq!(family_of_spec(&s).samples, samples);
    }
    // BASE_LEVEL other than 0, LAST_LEVEL 0 or past 3, MAX_MIP of no meaning: named.
    let mut w = msaa_words(14, 2, 1);
    w[3] |= 1 << 12;
    assert_eq!(texture_spec(&w).unwrap_err(), name::TEXTURE_MSAA_RANGE);
    for last in [0u32, 4, 7] {
        assert_eq!(texture_spec(&msaa_words(14, last, 1)).unwrap_err(), name::TEXTURE_MSAA_RANGE, "last {last}");
    }
    // MAX_MIP: only the log2 (2 for 4 samples); 0, the count and any other value are named.
    for mm in [0u32, 1, 3, 4, 9] {
        let mut w = msaa_words(14, 2, 1);
        w[5] = mm << 4;
        assert_eq!(texture_spec(&w).unwrap_err(), name::TEXTURE_MSAA_RANGE, "max_mip {mm}");
    }
    // A mode addrlib has no multisample layout for is the layout's refusal, kept as the spec's (the layout is a hole, the spec is made).
    let mut w = msaa_words(14, 2, 1);
    w[3] = (w[3] & !(0x1f << 20)) | (9 << 20);
    assert_eq!(texture_spec(&w).unwrap().layout.unwrap_err().name(), "detile_msaa_unmodeled");
    // A store through one is a one level storage view of the same samples and layers (covmsaast: the translator writes a multisampled storage
    // image with the `Sample` operand; RDNA2 ISA 8.2.3 Table 42, DIM 6 and 7), for every count and both types; the sampled spec is the same
    // description. Every other field is read as the sampled one's, so the range refusals above hold for the storage use too.
    let stored = ImageUses { store: true, ..Default::default() };
    for (last, samples) in [(1u32, 2u32), (2, 4), (3, 8)] {
        for (ty, layers) in [(14u32, 1u32), (15, 3)] {
            let w = msaa_words(ty, last, layers);
            let (view, sampled) = (texture_spec_view(&w, false, stored, true).unwrap(), texture_spec(&w).unwrap());
            assert_eq!((view.dim, view.samples, view.levels, view.base_level, view.view_levels, view.layers, view.view_layers, view.base_layer),
                (sampled.dim, samples, 1, 0, 1, layers, layers, 0), "type {ty}, {samples} samples");
            assert_eq!(view.format, sampled.format);
        }
    }
    let mut w = msaa_words(14, 2, 1);
    w[3] |= 1 << 12;
    assert_eq!(texture_spec_view(&w, false, stored, true).unwrap_err(), name::TEXTURE_MSAA_RANGE);
    for last in [0u32, 4, 7] {
        assert_eq!(texture_spec_view(&msaa_words(14, last, 1), false, stored, true).unwrap_err(), name::TEXTURE_MSAA_RANGE, "last {last}");
    }
    // Every format code: the storage use is named exactly where the format has no multisampled storage form (not block compressed, a texel of 1, 2, 4,
    // 8 or 16 bytes: the sizes `msaaimg::uint_format` has an integer view of), and never for a sampled one.
    for code in 0..512u32 {
        let w = with_format_of(msaa_words(14, 2, 1), code);
        let form = rdna::format::gfx10(code as u16).is_some_and(|f| !f.block && msaaimg::uint_format(f.bytes()).is_some());
        let stored_err = texture_spec_view(&w, false, stored, true).err();
        assert_eq!(stored_err == Some(name::IMAGE_MSAA_STORAGE), !form, "format {code}: {stored_err:?}");
        assert_ne!(texture_spec_view(&w, false, ImageUses::default(), false).err(), Some(name::IMAGE_MSAA_STORAGE), "format {code} sampled");
    }
    // A format with no multisampled storage form (a 12-byte texel, a block-compressed one) is named, and only for the storage use.
    for code in [74u32, 181] {
        let w = with_format_of(msaa_words(14, 2, 1), code);
        assert_eq!(texture_spec_view(&w, false, stored, true).unwrap_err(), name::IMAGE_MSAA_STORAGE, "format {code}");
        assert_ne!(texture_spec_view(&w, false, ImageUses::default(), false).err(), Some(name::IMAGE_MSAA_STORAGE), "format {code} sampled");
    }
}

/// `words` with the T# format code `code` (word 1 bits 20 to 28).
fn with_format_of(mut words: [u32; 8], code: u32) -> [u32; 8] {
    words[1] = (words[1] & !(0x1ff << 20)) | (code << 20);
    words
}

/// Must change nothing: a one-sample T# has one sample, no multisample layout and the family it had; the multisampled read is no view interval.
#[test]
fn a_single_sample_t_sharp_is_as_it_was() {
    let s = texture_spec(&good()).unwrap();
    assert_eq!(s.samples, 1);
    assert!(s.layout.as_ref().unwrap().msaa.is_none());
    assert_eq!(family_of_spec(&s).samples, 1);
    assert!(view_fill(&texture_spec(&msaa_words(14, 2, 1)).unwrap()).is_none());
}

/// The first contents of a multisampled image: every fragment plane of a layer detiled (`detile_slice_msaa`), the planes `plane_stride` apart, and each
/// plane equal to the layout's own plane; the planes tile back to the bytes the layout holds (the sync's inverse), per sample and per slice.
#[test]
fn the_planes_of_a_multisampled_layer_round_trip_per_sample() {
    for (last, samples) in [(1u32, 2usize), (2, 4), (3, 8)] {
        let s = texture_spec(&msaa_words(15, last, 2)).unwrap();
        let layout = s.layout.as_ref().unwrap();
        let ms = layout.msaa.as_deref().unwrap();
        let bytes: Vec<u8> = (0..layout.slice_size as usize).map(|i| (i.wrapping_mul(2654435761) >> 7) as u8).collect();
        for layer in 0..2u32 {
            let (mut staging, mut regions) = (Vec::new(), Vec::new());
            detile_slice_msaa(ms, &bytes, layer, &mut staging, &mut regions);
            assert_eq!(regions.len(), 1);
            let r = regions[0];
            assert_eq!((r.mip, r.layer, r.width, r.height, r.depth), (0, layer, 64, 32, samples as u32));
            let stride = super::super::msaaimg::plane_stride(64, 32, ms.elem_log2) as usize;
            let plane = 64 * 32 * 4;
            let mut tight = vec![0u8; plane * samples];
            ms.detile_slice_into(&bytes, layer, &mut tight);
            let mut planes = vec![0u8; plane * samples];
            for sample in 0..samples {
                let from = r.buffer_offset as usize + sample * stride;
                assert_eq!(&staging[from..from + plane], &tight[sample * plane..(sample + 1) * plane], "samples {samples} layer {layer} sample {sample}");
                planes[sample * plane..(sample + 1) * plane].copy_from_slice(&staging[from..from + plane]);
            }
            // The sync's inverse: the planes tiled back and detiled again are the planes (the padding of the block holds no fragment, so the bytes
            // of the slice are compared through the planes, not whole).
            let mut back = vec![0u8; 2 * layout.slice_size as usize];
            ms.tile_slice(&planes, layer, &mut back).unwrap();
            let mut again = vec![0u8; plane * samples];
            ms.detile_slice_into(&back[layer as usize * layout.slice_size as usize..], layer, &mut again);
            assert_eq!(again, tight, "samples {samples} layer {layer}");
        }
    }
}

/// covdesc2t R3 and R4 (COVDESC-0005, 0015, 0016, 0018, 0020, 0021): every bit no source defines is read and ignored with a census row; nothing else moves.
#[test]
fn r3_every_inert_t_sharp_bit_is_read_and_counted() {
    // (word, bit) -> the INERT row (index in `INERT`) it falls in.
    let row = |w: usize, b: u32| INERT.iter().position(|&(iw, mask, _)| iw == w && mask >> b & 1 != 0);
    let cases: Vec<(usize, u32)> = [(1usize, vec![29u32]), (4, vec![14, 15, 29, 30, 31]), (5, (8..20).chain(27..32).collect())]
        .into_iter().flat_map(|(w, bits)| bits.into_iter().map(move |b| (w, b))).collect();
    let mut all = good();
    for &(w, b) in &cases {
        let mut t = good();
        t[w] |= 1 << b;
        all[w] |= 1 << b;
        assert_eq!(unread_field(&t), None, "w{w} bit {b}");
        let s = texture_spec(&t).unwrap();
        assert_eq!(s.format, vk::Format::R8G8B8A8_UNORM, "w{w} bit {b}");
        let r = row(w, b).expect("a row");
        assert_eq!(inert_notes(&t), 1 << r, "w{w} bit {b}");
    }
    // Together: no refusal, the decode of the plain T# (every field the decode reads is the same), and one count per row.
    assert_eq!(unread_field(&all), None);
    let (a, b) = (texture_spec(&all).unwrap(), texture_spec(&good()).unwrap());
    assert_eq!((a.format, a.dim, a.levels, a.layers, a.t.width, a.t.height, format!("{:?}", a.swizzle), a.base_level, a.view_levels), (b.format, b.dim, b.levels, b.layers, b.t.width, b.t.height, format!("{:?}", b.swizzle), b.base_level, b.view_levels));
    assert_eq!(inert_notes(&all), 0x3f);
    assert_eq!(inert_notes(&good()), 0);
    // Must change nothing: the neighbours that stay refused or read are not counted: w4 bit 13, w5 bits 23, 24, 26 (refused), perf_mod and LOD_HDW_CNT_EN (read).
    assert_eq!(unread_field(&with(4, 1 << 13)).map(|f| f.0), Some("w4_gap"));
    for b in [23, 24, 26] {
        assert_eq!(unread_field(&with(5, 1 << b)).map(|f| f.0), Some("w5_upper"));
        assert_eq!(inert_notes(&with(5, 1 << b)), 0);
    }
    assert_eq!(inert_notes(&with(5, (7 << 20) | (1 << 25) | (15 << 4))), 0);
    // MIN_LOD_WARN has no consumer the engine runs: a MIMG with LWE is refused before any T# is read (`vgpr_mimg_lwe_unsized`), MODE LOD_CLAMPED reads 0.
    assert_eq!(inert_notes(&with(5, 1 << 8)), 1 << 5);
}

/// covdesc2t R7 (COVDESC-0017): ARRAY_PITCH (w5 bits 3:0) by type: not described for 1D, 2D and 2D MSAA (any value read and ignored, counted); for 3D bits 3:1 are
/// read and ignored and bit 0 (SRV or UAV) is the volume rule's (`volume_uav_refusal`); for the array types 11, 12, 13, 15 a nonzero value is a quilt, refused by name.
#[test]
fn array_pitch_by_type() {
    for ty in [8u32, 9, 14] {
        for v in 0..16u32 {
            let mut w = good();
            w[3] = (w[3] & !(0xf << 28) & !(0x1f << 20)) | (ty << 28) | (if ty == 8 { 24 } else { 9 } << 20);
            w[5] = v;
            if ty == 14 { w[5] |= 1 << 4; w[3] |= 1 << 16; }
            assert_eq!(unread_field(&w), None, "type {ty} pitch {v}");
            assert_eq!(inert_notes(&w) >> 6 & 1, u16::from(v != 0), "type {ty} pitch {v}");
        }
    }
    for ty in [11u32, 12, 13, 15] {
        let mut w = good();
        w[3] = (w[3] & !(0xf << 28)) | (ty << 28);
        assert_eq!(unread_field(&w), None);
        for v in 1..16u32 {
            w[5] = v;
            assert_eq!(unread_field(&w).map(|f| f.0), Some("array_pitch"), "type {ty} pitch {v}");
        }
    }
    let mut vol = good();
    vol[3] = (vol[3] & !(0xf << 28)) | (10 << 28);
    for v in 0..16u32 {
        vol[5] = v;
        assert_eq!(unread_field(&vol), None, "3D pitch {v}");
        // Bits 3:1 are counted; bit 0 is the SRV or UAV bit, read by the volume rule and not counted.
        assert_eq!(inert_notes(&vol) >> 6 & 1, u16::from(v & 0xe != 0), "3D pitch {v}");
    }
}

/// covdesc2t R7 and covdesc2t2 R7b (COVDESC-0017): a 3D T# with ARRAY_PITCH bit 0 set is a UAV view, a window of slices BASE_ARRAY..=DEPTH of the one level it names: from slice 0
/// it is the plain volume of DEPTH + 1 slices (a chain, MAX_MIP, adds no level to a storage view: the image is that one level); from another slice it is a sliced view
/// (`VK_EXT_image_sliced_view_of_3d`) on a device that offers it, `texture_3d_slice_view_unavailable` on one that does not and for a sampled use; another level is
/// `texture_3d_uav_depth_unknown` (no field holds the volume's depth the level's offset needs). The SRV (bit 0 clear) is as it was.
#[test]
fn a_3d_uav_t_sharp_is_the_window_of_slices() {
    let vol = volume_of(0x1000_0000, (8, 8, 8), 56);
    let srv = texture_spec(&vol).unwrap();
    let store = ImageUses { store: true, ..Default::default() };
    let uav = |f: &dyn Fn(&mut [u32; 8]), storage: bool| {
        let mut w = vol;
        w[5] |= 1;
        f(&mut w);
        texture_spec_view(&w, false, store, storage)
    };
    // From slice 0, level 0, no chain: the same volume as the SRV of the same words.
    let s = uav(&|_| {}, false).unwrap();
    assert_eq!((s.dim, s.depth, s.levels, s.slices, s.layout.as_ref().unwrap().slice_size), (srv.dim, srv.depth, srv.levels, (0, 0), srv.layout.as_ref().unwrap().slice_size));
    // A shorter window of the same volume: the image holds slices 0..=DEPTH, and the slice address does not depend on the depth of one level.
    let mut shallow = vol;
    shallow[4] = (shallow[4] & !0x1fff) | 3;
    shallow[5] |= 1;
    let s = texture_spec(&shallow).unwrap();
    assert_eq!((s.dim, s.depth), (Dim::D3, 4));
    // A chain on a storage view: the image is level 0 alone, whatever MAX_MIP says; a sampled use of it stays named.
    let st = uav(&|w| w[5] |= 3 << 4, true).unwrap();
    assert_eq!((st.dim, st.levels, st.view_levels, st.base_level, st.slices), (Dim::D3, 1, 1, 0, (0, 0)));
    assert_eq!(uav(&|w| w[5] |= 3 << 4, false).unwrap_err(), name::TEXTURE_3D_UAV_DEPTH);
    // A window that starts above slice 0: a sliced view where the device offers it, and only for a storage view.
    for offered in [false, true] {
        crate::gpu::vk::made_up_sliced_view_of_3d(Some(offered));
        let r = uav(&|w| w[4] |= 2 << 16, true);
        if offered {
            let s = r.unwrap();
            assert_eq!((s.dim, s.depth, s.levels, s.slices), (Dim::D3, 8, 1, (2, 6)), "the window of slices 2..=7");
            // A window of the last slice alone, and the window whose first slice is the last.
            let one = uav(&|w| w[4] |= 7 << 16, true).unwrap();
            assert_eq!(one.slices, (7, 1));
        } else {
            assert_eq!(r.unwrap_err(), name::TEXTURE_3D_SLICE_VIEW);
        }
        assert_eq!(uav(&|w| w[4] |= 2 << 16, false).unwrap_err(), name::TEXTURE_3D_SLICE_VIEW, "a sampled view has no slice window");
        // An empty window (BASE_ARRAY past DEPTH) has no slice to view: named, with or without the feature.
        assert_eq!(uav(&|w| w[4] |= 8 << 16, true).unwrap_err(), name::TEXTURE_3D_SLICE_VIEW);
        // Another level stays named, with or without the feature.
        assert_eq!(uav(&|w| w[3] |= (1 << 12) | (1 << 16), true).unwrap_err(), name::TEXTURE_3D_UAV_DEPTH);
    }
    crate::gpu::vk::made_up_sliced_view_of_3d(None);
    // Must change nothing: an SRV carries BASE_ARRAY and levels as before (the base array is ignored) and a 2D T# with bit 0 is the plain 2D view.
    let mut srv_base = vol;
    srv_base[4] |= 2 << 16;
    let s = texture_spec_view(&srv_base, false, store, true).unwrap();
    assert_eq!((s.dim, s.slices), (Dim::D3, (0, 0)));
    assert_eq!(texture_spec(&with(5, 1)).unwrap().dim, Dim::D2);
    assert_eq!(saved_texture_layout(&Tsharp::decode(&vol)).map(|r| r.0.slices), Ok(8));
    let mut w = vol;
    w[5] |= 1;
    assert_eq!(saved_texture_layout(&Tsharp::decode(&w)).map(|r| r.0.slices), Ok(8));
    // The saved layout of a UAV T# is the one level of its slices, with or without a window or a chain.
    w[4] |= 2 << 16;
    w[5] |= 3 << 4;
    assert_eq!(saved_texture_layout(&Tsharp::decode(&w)).map(|r| (r.0.slices, r.0.levels)), Ok((8, 1)));
}

/// covdesc2t R9 (COVDESC-0024): a DCC T# whose levels a command that ran wrote this frame reads with no start hole name: the view check asks the write ledger first
/// (`view_levels_check` with `written`), so the image's plain texels are the writer's, never DCC bytes decoded. A level no writer recorded and the save did not fill stays
/// `texture_view_unfilled`; a level whose writer was refused stays `read_before_write`.
#[test]
fn a_dcc_texture_a_native_writer_wrote_reads_without_texture_dcc() {
    let mut w = good();
    w[5] = 3 << 4;
    w[3] |= 3 << 16;
    w[6] = DCC_ENABLE;
    let s = texture_spec(&w).unwrap();
    assert!(s.dcc);
    let (base, last) = (s.t.base_level, s.t.last_level);
    // Nothing of the save filled: the writer's levels are the proof, every one of them.
    assert_eq!(view_levels_check((9, 9), base, last, false, true, |_| true, |_| false), None);
    // One level without a writer is named; with a refused writer it is the read before write.
    assert_eq!(view_levels_check((9, 9), base, last, false, true, |l| l != 2, |_| false), Some(name::TEXTURE_VIEW_UNFILLED));
    assert_eq!(view_levels_check((9, 9), base, last, false, true, |l| l != 2, |l| l == 2), Some(hole::READ_BEFORE_WRITE));
    // Must change nothing: a plain (no DCC) T# of the same words checks the same.
    w[6] = 0;
    assert!(!texture_spec(&w).unwrap().dcc);
    assert_eq!(view_levels_check((0, 3), base, last, false, true, |_| false, |_| false), None);
}

/// covdesc2t R2 (COVDESC-0002): a MIN_LOD past the view's last level is that level for a view of samples and gathers (Vulkan `d' = max(level_base + clamp(lambda, 0, q),
/// minLod)`, VUID-VkImageViewMinLodCreateInfoEXT-minLod-06456), is none for a view of fetches and stores alone (no LOD is computed: covdesc2t2), stays named for a mixed view, and a
/// one level view needs no minLod.
#[test]
fn min_lod_past_the_view_clamps_for_sample_and_gather_and_is_none_for_fetch() {
    let mut w = good();
    w[5] = 3 << 4;
    w[3] |= 3 << 16;
    let at = |lod: u32| {
        let mut x = w;
        x[1] |= lod << 8;
        texture_spec(&x).unwrap()
    };
    let sample = ImageUses { sample: true, ..Default::default() };
    let gather = ImageUses { gather: true, ..Default::default() };
    let both = ImageUses { sample: true, gather: true, ..Default::default() };
    let past = at(0xfff);
    for u in [sample, gather, both] {
        assert_eq!(view_min_lod(&past.t, 4, false, true, u), Ok(3 * 256));
        assert_eq!(view_min_lod(&at(3 * 256 + 1).t, 4, false, true, u), Ok(3 * 256));
        // In range it is the value, as before; the feature is still needed for a view of several levels.
        assert_eq!(view_min_lod(&at(0x180).t, 4, false, true, u), Ok(0x180));
        // covdesc2t6 R1: a device without the view's `minLod` takes the clamp on the sampler (`sampler_lod_floor`), the view carries none; a storage view carries none either (Ok(0), ISA Tables 45 and 46).
        assert_eq!(view_min_lod(&past.t, 4, false, false, u), Ok(0));
        assert_eq!(view_min_lod(&past.t, 4, true, true, u), Ok(0));
        // An in-range value still needs the feature, as before.
        assert_eq!(view_min_lod(&at(0x180).t, 4, false, false, u), Err(name::TEXTURE_MIN_LOD));
    }
    // A depth-comparison sample is a sample (covdesc2t2): the same clamp.
    let compare = ImageUses { other: true, compared: true, ..Default::default() };
    assert_eq!(view_min_lod(&past.t, 4, false, true, compare), Ok(3 * 256));
    // Nothing proven, a sample with another use, a fetch with another use and another use alone stay named. A view that mixes a sample with a fetch or a store
    // (one VkImageView cannot carry the clamp for one and none for the other) carries none: the sampler's `minLod` is the clamp (covdesc2t6 R1, `sampler_lod_floor`),
    // on every device.
    for u in [ImageUses::default(), ImageUses { sample: true, other: true, ..Default::default() }, ImageUses { fetch: true, other: true, ..Default::default() }, ImageUses { other: true, ..Default::default() }] {
        assert_eq!(view_min_lod(&past.t, 4, false, true, u), Err(name::TEXTURE_MIN_LOD_RANGE), "{u:?}");
    }
    for u in [ImageUses { sample: true, fetch: true, ..Default::default() }, ImageUses { sample: true, store: true, ..Default::default() },
              ImageUses { gather: true, fetch: true, store: true, ..Default::default() }, ImageUses { other: true, compared: true, fetch: true, ..Default::default() }] {
        for supported in [false, true] {
            assert_eq!(view_min_lod(&past.t, 4, false, supported, u), Ok(0), "{u:?} {supported}");
        }
    }
    // A fetch or a store computes no LOD (covdesc2t2 R2b): no MIN_LOD reaches it, so the view carries none, on a device with or without the feature.
    for u in [ImageUses { fetch: true, ..Default::default() }, ImageUses { store: true, ..Default::default() }, ImageUses { fetch: true, store: true, ..Default::default() }] {
        for supported in [false, true] {
            assert_eq!(view_min_lod(&past.t, 4, false, supported, u), Ok(0), "{u:?} {supported}");
            assert_eq!(view_min_lod(&past.t, 1, false, supported, u), Ok(0), "{u:?} {supported}");
        }
    }
    // A one level view: the level is the base on every device, so no extension is carried.
    assert_eq!(view_min_lod(&past.t, 1, false, true, sample), Ok(0));
    assert_eq!(view_min_lod(&past.t, 1, false, false, sample), Ok(0));
    assert_eq!(view_min_lod(&past.t, 1, false, true, ImageUses { fetch: true, ..Default::default() }), Ok(0));
    // covdesc2t3 R2c: a view of one level has no level for the clamp to choose, so any mix of samples, gathers, fetches, stores and compares carries none, on every device;
    // a resource info or LOD query (`other`) reports the LOD itself and keeps the named refusal.
    for u in [ImageUses { sample: true, fetch: true, ..Default::default() }, ImageUses { sample: true, gather: true, fetch: true, store: true, ..Default::default() },
              ImageUses { sample: true, store: true, ..Default::default() }, ImageUses { gather: true, fetch: true, ..Default::default() }, ImageUses { other: true, compared: true, fetch: true, ..Default::default() }] {
        for supported in [false, true] {
            assert_eq!(view_min_lod(&past.t, 1, false, supported, u), Ok(0), "{u:?} {supported}");
        }
    }
    for u in [ImageUses { sample: true, other: true, ..Default::default() }, ImageUses { fetch: true, other: true, ..Default::default() }, ImageUses { other: true, ..Default::default() }] {
        assert_eq!(view_min_lod(&past.t, 1, false, true, u), Err(name::TEXTURE_MIN_LOD_RANGE), "{u:?}");
    }
    // Must change nothing: a sample with another use (a LOD query or resource info) on a view of several levels is still the named refusal.
    assert_eq!(view_min_lod(&past.t, 4, false, true, ImageUses { sample: true, other: true, ..Default::default() }), Err(name::TEXTURE_MIN_LOD_RANGE));
    // BASE_LEVEL 2, view of levels 2..=5: the clamp is the absolute index of the last level.
    let mut b = w;
    b[5] = 6 << 4;
    b[3] = (b[3] & !(0xff << 12)) | (2 << 12) | (5 << 16);
    b[1] |= 0xfff << 8;
    let s = texture_spec(&b).unwrap();
    assert_eq!(view_min_lod(&s.t, s.view_levels, false, true, sample), Ok(5 * 256));
    // Must change nothing: the value at or below the base is 0 and the value within the view passes.
    assert_eq!(view_min_lod(&at(0).t, 4, false, true, sample), Ok(0));
    assert_eq!(view_min_lod(&at(3 * 256).t, 4, false, true, sample), Ok(3 * 256));
}

/// covdesc2t R5 (COVDESC-0006): DST_SEL 2 is `SQ_SEL_N_BC_1` (one, except a border texel): ONE in the view, named where the S# addresses with its border;
/// 3 is ONE without a border case.
#[test]
fn dst_sel_two_is_one_without_border_and_named_with_border() {
    let two = |pos: u32| with(3, (good()[3] & !(7 << (3 * pos))) | (2 << (3 * pos)));
    for pos in 0..4 {
        let s = texture_spec(&two(pos)).unwrap();
        let m = [s.swizzle.r, s.swizzle.g, s.swizzle.b, s.swizzle.a];
        assert_eq!(m[pos as usize], vk::ComponentSwizzle::ONE, "select {pos}");
        assert_eq!(m.iter().filter(|c| **c == vk::ComponentSwizzle::ONE).count(), 1);
        assert!(has_n_bc_1(&two(pos)));
        // An S# with no border addressing: the view's own mapping, nothing named; with a border clamp mode (4..7 in any axis) the use is named.
        for clamp in 0..8u32 {
            for axis in 0..3 {
                let smp = [clamp << (3 * axis), 0, 0, 0];
                let r = border_check(&smp, &two(pos));
                if clamp >= 4 {
                    assert_eq!(r, Err(name::TEXTURE_DST_SEL_N_BC_1_BORDER), "clamp {clamp} axis {axis}");
                } else {
                    assert!(r.is_ok(), "clamp {clamp} axis {axis}");
                }
            }
        }
    }
    assert!(!has_n_bc_1(&good()));
    // Must change nothing: a T# with no 2 is border-checked as before (the identity needs no mapping); 3 (RESERVED_1) is ONE with no border case (covdesc2t2).
    assert_eq!(border_check(&[6, 0, 0, 0], &good()), Ok(None));
    let three = with(3, (good()[3] & !7) | 3);
    assert_eq!(texture_spec(&three).unwrap().swizzle.r, vk::ComponentSwizzle::ONE);
    assert!(!has_n_bc_1(&three));
    assert_eq!(border_check(&[6, 0, 0, 0], &three), Ok(None));
}

/// covdesc2t R8 and covdesc2t2 R8b (COVDESC-0007): every BASE_LEVEL, LAST_LEVEL and MAX_MIP value has a view. A LAST_LEVEL past the chain ends the view at the chain's last level, a
/// BASE_LEVEL past the chain is that last level, a BASE_LEVEL above LAST_LEVEL is the one level BASE_LEVEL, and a chain longer than the size allows is the size's own chain
/// (`effective_mips`); a storage view reads BASE_LEVEL only. The census row (bit 7) counts exactly the T#s a clamp changes.
#[test]
fn every_mip_range_has_a_view_and_clamps_are_counted() {
    let r = |base: u32, last: u32, max_mip: u32, storage: bool| {
        let mut w = good();
        w[3] = (w[3] & !(0xff << 12)) | (base << 12) | (last << 16);
        w[5] = max_mip << 4;
        texture_spec_view(&w, false, ImageUses::default(), storage)
    };
    let notes = |base: u32, last: u32, max_mip: u32| {
        let mut w = good();
        w[3] = (w[3] & !(0xff << 12)) | (base << 12) | (last << 16);
        w[5] = max_mip << 4;
        inert_notes(&w) >> 7 & 1
    };
    // (the census: LAST past the chain, inside it, MAX_MIP 0 with LAST above, base past the chain, base above last)
    assert_eq!((notes(0, 5, 3), notes(0, 3, 3), notes(0, 2, 3), notes(0, 5, 0), notes(4, 5, 3), notes(3, 2, 3), notes(2, 2, 3)), (1, 0, 0, 0, 1, 1, 0));
    for last in 3..7 {
        let s = r(0, last, 3, false).unwrap();
        assert_eq!((s.levels, s.base_level, s.view_levels, s.t.last_level), (4, 0, 4, 3), "last {last}");
    }
    let s = r(2, 6, 3, false).unwrap();
    assert_eq!((s.levels, s.base_level, s.view_levels), (4, 2, 2));
    // Nothing is past it: MAX_MIP 0 says the resource has LAST_LEVEL + 1 levels.
    let s = r(0, 3, 0, false).unwrap();
    assert_eq!((s.levels, s.view_levels), (4, 4));
    // Within the chain: as before.
    assert_eq!(r(1, 2, 3, false).unwrap().view_levels, 2);
    // BASE_LEVEL past the chain: the chain's last level (both fields past it too).
    let s = r(4, 6, 3, false).unwrap();
    assert_eq!((s.levels, s.base_level, s.view_levels, s.t.last_level), (4, 3, 1, 3));
    // BASE_LEVEL above LAST_LEVEL: the one level BASE_LEVEL (inside the chain, and with MAX_MIP 0 the chain reaches the base).
    let s = r(3, 2, 3, false).unwrap();
    assert_eq!((s.levels, s.base_level, s.view_levels), (4, 3, 1));
    let s = r(3, 1, 0, false).unwrap();
    assert_eq!((s.levels, s.base_level, s.view_levels), (4, 3, 1));
    // A chain longer than 64 texels allow (7 levels for 64x32) is the size's chain; the view is clamped into it.
    let s = r(0, 6, 7, false).unwrap();
    assert_eq!((s.levels, s.view_levels, s.t.last_level), (7, 7, 6));
    let s = r(9, 12, 12, false).unwrap();
    assert_eq!((s.levels, s.base_level, s.view_levels), (7, 6, 1));
    // A storage view of the same T# is its base level (LAST_LEVEL is not read), the base past the chain the chain's last level.
    let st = r(0, 6, 3, true).unwrap();
    assert_eq!((st.base_level, st.view_levels, st.t.last_level), (0, 1, 0));
    let st = r(4, 4, 3, true).unwrap();
    assert_eq!((st.base_level, st.view_levels, st.t.last_level, st.levels), (3, 1, 3, 4));
    // `view_range` is the one rule the readers of the levels take, and it agrees with the decode for every field value.
    for base in 0..16u32 {
        for last in 0..16u32 {
            for max_mip in 0..16u32 {
                let s = r(base, last, max_mip, false).unwrap();
                let t = Tsharp::decode(&{ let mut w = good(); w[3] = (w[3] & !(0xff << 12)) | (base << 12) | (last << 16); w[5] = max_mip << 4; w });
                assert_eq!(view_range(&t), (s.t.base_level, s.t.last_level), "{base} {last} {max_mip}");
                assert!(s.t.base_level <= s.t.last_level && s.t.last_level < s.levels && s.levels <= 7);
            }
        }
    }
    // Must change nothing: a multisampled T# is its one level whatever the fields say.
    assert_eq!(effective_mips(2, 5, 3, 64), (4, 2, 3));
}

/// covdesc2t R6 (COVDESC-0013): the 1D census row counts a HEIGHT other than 1 (the field is not read), the same T# at height 1 counts none, and the layout is the 2D one of height 1:
/// a 1D T# and the 2D T# of the same size and height 1 lay out the same bytes.
#[test]
fn one_d_types_lay_out_as_2d_of_height_one() {
    let mk = |ty: u32, height_field: u32| {
        let mut w = good();
        w[2] = 15 | (height_field << 14) | (1 << 31);
        w[3] = (w[3] & !(0xf << 28) & !(0x1f << 20)) | (ty << 28) | (24 << 20);
        w
    };
    let one = texture_spec(&mk(8, 31)).unwrap();
    let two = texture_spec(&mk(9, 0)).unwrap();
    assert_eq!(one.layout.as_ref().unwrap().slice_size, two.layout.as_ref().unwrap().slice_size);
    assert_eq!((one.dim, one.t.width, one.t.height), (Dim::D2, 64, 1));
    assert_eq!(inert_notes(&mk(8, 31)) >> 8 & 1, 1);
    assert_eq!(inert_notes(&mk(8, 0)) >> 8 & 1, 0);
    assert_eq!(inert_notes(&mk(9, 31)) >> 8 & 1, 0);
    // Mips run from the width alone: a height field larger than the width does not lengthen the chain.
    let mut w = mk(8, 16000);
    w[5] = 6 << 4;
    assert_eq!(texture_spec(&w).unwrap().levels, 7);
    assert_eq!(texture_spec(&mk(9, 16000)).map(|s| s.levels), Ok(1));
    // The layers of a 1D array are DEPTH, as for a 2D array; `texture_layers` and the saved layout agree.
    let mut a = mk(12, 0);
    a[4] = 3;
    assert_eq!(texture_spec(&a).unwrap().layers, 4);
    assert_eq!(texture_layers(&a), (0, 4));
    // A linear 1D T# takes the custom pitch of a linear 2D one (the PITCH_MSB bit is read, ISA Table 45).
    let mut l = mk(8, 0);
    l[3] &= !(0x1f << 20);
    assert_eq!(unread_field(&with(4, 1 << 13)).map(|f| f.0), Some("w4_gap"));
    l[4] = 1 << 13;
    assert_eq!(unread_field(&l), None);
}

/// covdesc2t2 R3 and R4 (COVDESC-0003, 0004, 0046): FORMAT 0 (INVALID) and an id no AMD table defines make an unbound resource (RDNA2 ISA: "A resource set to all zeros
/// acts as an unbound texture or buffer (return 0,0,0,0)"); a defined id is never one, whether or not this engine maps it.
#[test]
fn format_zero_and_undefined_ids_are_unbound_and_defined_ids_never_are() {
    let with_format = |id: u32| with(1, (good()[1] & !(0x1ff << 20)) | (id << 20));
    // The ids Mesa `GFX10_FORMAT` names (160), by the same ranges the test of the table uses (78..=127, 155, 183..=264, 293..=511 are in no table).
    let defined: Vec<u16> = (0..512u16).filter(|&id| format_defined(id)).collect();
    assert_eq!(defined.len(), 160);
    for id in [0u16, 77, 128, 154, 156, 182, 265, 292] {
        assert!(format_defined(id), "{id}");
    }
    for id in [78u16, 127, 155, 183, 264, 293, 511] {
        assert!(!format_defined(id), "{id}");
    }
    // INVALID, and every undefined id: unbound.
    assert!(is_unbound(&[0; 8]));
    assert!(is_unbound(&with_format(0)));
    for id in [78u32, 100, 127, 155, 183, 200, 264, 293, 400, 511] {
        assert!(is_unbound(&with_format(id)), "{id}");
    }
    // Must change nothing: every defined id is bound, the ones this engine maps and the ones it refuses by name (8_USCALED is 3).
    for id in 1..512u32 {
        if format_defined(id as u16) {
            assert!(!is_unbound(&with_format(id)), "{id}");
        }
    }
    assert!(!is_unbound(&good()));
    assert_eq!(texture_spec(&with_format(3)).unwrap_err(), name::TEXTURE_FORMAT, "a defined id this engine does not map keeps its refusal");
    // The census bits (covdesc2t2): 9 an undefined id, 10 a DST_SEL of 3, 11 an unbound resource.
    let bits = |w: &[u32; 8]| inert_notes(w) >> 9 & 7;
    assert_eq!(bits(&good()), 0);
    assert_eq!(bits(&with_format(0)), 0b100);
    assert_eq!(bits(&with_format(200)), 0b101);
    assert_eq!(bits(&with(3, (good()[3] & !(7 << 6)) | (3 << 6))), 0b010);
    assert_eq!(bits(&with(3, (good()[3] & !7) | 2)), 0, "DST_SEL 2 is defined (N_BC_1)");
}

/// covdesc2t2 R3: the T# of the zero stand-in of an unbound resource is an ordinary T# of the dimension the code names (a 1x1 one level RGBA8 image whose selects
/// are all the constant 0), in a slot of its own for the stores that land in the scratch; no stand-in is itself unbound.
#[test]
fn the_stand_in_of_an_unbound_resource_is_an_ordinary_zero_texture_of_the_codes_dimension() {
    let zero = vk::ComponentSwizzle::ZERO;
    for (ty, depth, dim) in [(8u32, 1u32, Dim::D2), (9, 1, Dim::D2), (10, 1, Dim::D3), (11, 6, Dim::Cube), (12, 1, Dim::D2Array), (13, 1, Dim::D2Array)] {
        for written in [false, true] {
            let words = unbound_words(ty, depth, written);
            assert!(!is_unbound(&words), "ty {ty}");
            let s = texture_spec(&words).unwrap_or_else(|e| panic!("ty {ty}: {e}"));
            assert_eq!((s.dim, s.format, s.levels, s.t.width, s.t.height), (dim, vk::Format::R8G8B8A8_UNORM, 1, 1, 1), "ty {ty}");
            assert_eq!((s.swizzle.r, s.swizzle.g, s.swizzle.b, s.swizzle.a), (zero, zero, zero, zero), "every read is 0,0,0,0");
            assert!(s.layout.is_ok(), "ty {ty}: {:?}", s.layout);
            assert!(!s.dcc);
            assert!(is_unbound_base(s.t.base), "ty {ty}");
            assert_eq!(is_unbound_scratch(s.t.base), written, "ty {ty}");
            // The slot holds the image: every layer of a 64 KiB slice fits before the next slot.
            let slice = s.layout.as_ref().unwrap().slice_size;
            assert!(slice * u64::from(s.layers) <= 0x10_0000, "ty {ty}: {slice} x {}", s.layers);
        }
    }
    // Every slot is its own range, and no guest address of an allocation is one.
    let bases: std::collections::BTreeSet<u64> = (8u32..=13).flat_map(|ty| [false, true].map(|w| Tsharp::decode(&unbound_words(ty, 1, w)).base)).collect();
    assert_eq!(bases.len(), 12);
    assert!(!is_unbound_base(0x10_0000_0000) && !is_unbound_base(0) && !is_unbound_base(Tsharp::decode(&good()).base));
    // The cube of six faces and the volume of one slice: the shader's own dimension.
    assert_eq!(texture_spec(&unbound_words(11, 6, false)).unwrap().layers, 6);
    assert_eq!(texture_spec(&unbound_words(10, 1, false)).unwrap().depth, 1);
}

/// covdesc2t3 R3b: the stand-in of every kind is an ordinary T#. The depth one is a 32-bit float image (its depth twin is made where a compare reads it), the integer ones
/// R32 UINT and SINT in the scratch slot with a storage view, the multisampled ones an 8-sample image of the Z_X mode: every one a 1x1 image whose selects are the constant 0, in a
/// slot of its own that holds every layer, not unbound itself.
#[test]
fn covdesc2t3_the_stand_in_of_every_kind_is_an_ordinary_zero_texture() {
    let zero = vk::ComponentSwizzle::ZERO;
    let storage_uses = ImageUses { other: true, ..Default::default() };
    for kind in [StandIn::Colour, StandIn::Depth, StandIn::Uint, StandIn::Sint] {
        let format = match kind {
            StandIn::Colour => vk::Format::R8G8B8A8_UNORM,
            StandIn::Depth => vk::Format::R32_SFLOAT,
            StandIn::Uint => vk::Format::R32_UINT,
            StandIn::Sint => vk::Format::R32_SINT,
        };
        let integer = matches!(kind, StandIn::Uint | StandIn::Sint);
        for ty in 8..=15u32 {
            let depth = if ty == 11 { 6 } else { 1 };
            for written in [false, true] {
                let words = unbound_words_of(kind, ty, depth, written);
                assert!(!is_unbound(&words), "{kind:?} ty {ty}");
                let t = Tsharp::decode(&words);
                assert_eq!(StandIn::of_base(t.base), Some(kind));
                assert_eq!(is_unbound_scratch(t.base), written);
                let s = if integer && !matches!(ty, 14 | 15) { texture_spec_view(&words, false, storage_uses, true) } else { texture_spec(&words) }
                    .unwrap_or_else(|e| panic!("{kind:?} ty {ty}: {e}"));
                assert_eq!((s.format, s.levels, s.t.width, s.t.height), (format, 1, 1, 1), "{kind:?} ty {ty}");
                assert_eq!(s.samples, if matches!(ty, 14 | 15) { 8 } else { 1 }, "{kind:?} ty {ty}");
                assert_eq!((s.swizzle.r, s.swizzle.g, s.swizzle.b, s.swizzle.a), (zero, zero, zero, zero));
                assert!(s.layout.is_ok() && !s.dcc, "{kind:?} ty {ty}: {:?}", s.layout);
                assert!(s.layout.as_ref().unwrap().slice_size * u64::from(s.layers) <= 0x10_0000, "{kind:?} ty {ty}");
            }
        }
    }
    // The depth stand-in has a depth twin; the colour and integer ones are the formats of their own (a compare of those is no depth sample).
    assert_eq!(depth_twin(texture_spec(&unbound_words_of(StandIn::Depth, 9, 1, false)).unwrap().format), Some(vk::Format::D32_SFLOAT));
    assert_eq!(depth_twin(texture_spec(&unbound_words(9, 1, false)).unwrap().format), None);
}
