// covdbz4: the fourth pass of the depth and stencil surface coverage: a stencil-only guest (S8_UINT), a guest depth held in another format
// (a 24-bit or 16-bit unorm in D32_SFLOAT), the fault values of a partially resident plane, and the shading rates. Sources: Vulkan Formats
// (mandatory format support, depth and stencil formats), Copies Table 1 (depth/stencil aspect copy), Fundamentals (fixed-point conversions),
// Mesa `gfx103.json` and `ac_descriptors.c` (the fields).
use super::*;
use super::covdbz::db;
use super::depthslice4::attachment;
use depth_formats::{convert, f32_to_unorm, held_with, unorm_to_f32, DepthConv, DepthOffer, Held, Way, DEPTH_FORMAT_UNOFFERED};
use vk::Format as F;

/// Rows COVDBZ-0002: the format a guest depth is held as under made-up device reports: every guest of the 2 bit field (with and without
/// stencil, 7 guests) under every format offered, none offered, and each format missing. The expected table is written out here, not derived.
#[test]
fn covdbz4_held_every_guest_with_made_up_offers() {
    let guests = [F::D16_UNORM, F::D16_UNORM_S8_UINT, F::X8_D24_UNORM_PACK32, F::D24_UNORM_S8_UINT, F::D32_SFLOAT, F::D32_SFLOAT_S8_UINT, F::S8_UINT];
    let missing = |f: fn(&mut DepthOffer)| { let mut o = DepthOffer::ALL; f(&mut o); o };
    let offers = [
        ("all", DepthOffer::ALL),
        ("none", DepthOffer::NONE),
        ("no d16s8", missing(|o| o.d16_s8 = false)),
        ("no x8d24", missing(|o| o.x8_d24 = false)),
        ("no d24s8", missing(|o| o.d24_s8 = false)),
        ("no s8", missing(|o| o.s8 = false)),
        ("no d32", missing(|o| o.d32 = false)),
        ("no d32s8", missing(|o| o.d32_s8 = false)),
        ("only d24s8", DepthOffer { d24_s8: true, ..DepthOffer::NONE }),
        ("only d16s8", DepthOffer { d16_s8: true, ..DepthOffer::NONE }),
        ("only d32s8", DepthOffer { d32_s8: true, ..DepthOffer::NONE }),
        ("only d32", DepthOffer { d32: true, ..DepthOffer::NONE }),
        ("no d16s8 and no d32s8", DepthOffer { d16_s8: false, d32_s8: false, ..DepthOffer::ALL }),
    ];
    let exact = |f| Ok(Held { format: f, conv: DepthConv::Exact });
    let conv = |f, c| Ok(Held { format: f, conv: c });
    let mut cases = 0;
    for (label, o) in offers {
        for g in guests {
            let want = match g {
                // The formats the engine always made are the guest format whatever the report says (the creation's own feature check decides).
                F::D16_UNORM | F::D32_SFLOAT | F::D32_SFLOAT_S8_UINT => exact(g),
                F::D16_UNORM_S8_UINT if o.d16_s8 => exact(g),
                F::D16_UNORM_S8_UINT if o.d32_s8 => conv(F::D32_SFLOAT_S8_UINT, DepthConv::Unorm16InF32),
                F::D16_UNORM_S8_UINT if o.d24_s8 => conv(F::D24_UNORM_S8_UINT, DepthConv::Unorm16InUnorm24),
                F::X8_D24_UNORM_PACK32 if o.x8_d24 => exact(g),
                F::X8_D24_UNORM_PACK32 if o.d32 => conv(F::D32_SFLOAT, DepthConv::Unorm24InF32),
                F::D24_UNORM_S8_UINT if o.d24_s8 => exact(g),
                F::D24_UNORM_S8_UINT if o.d32_s8 => conv(F::D32_SFLOAT_S8_UINT, DepthConv::Unorm24InF32),
                F::S8_UINT if o.s8 => exact(g),
                F::S8_UINT if o.d16_s8 => conv(F::D16_UNORM_S8_UINT, DepthConv::StencilInCombined),
                F::S8_UINT if o.d24_s8 => conv(F::D24_UNORM_S8_UINT, DepthConv::StencilInCombined),
                F::S8_UINT if o.d32_s8 => conv(F::D32_SFLOAT_S8_UINT, DepthConv::StencilInCombined),
                _ => Err(DEPTH_FORMAT_UNOFFERED),
            };
            assert_eq!(held_with(g, &o), want, "{label}: {g:?}");
            // Whatever the device holds the guest as, the held format has the aspects the guest's planes need (a stencil needs a stencil aspect).
            if let Ok(h) = held_with(g, &o) {
                let need = format_table::aspects(g).unwrap();
                assert!(format_table::aspects(h.format).unwrap().contains(need) || g == F::S8_UINT && format_table::aspects(h.format).unwrap().contains(vk::ImageAspectFlags::STENCIL), "{label}: {g:?}");
                assert_eq!(depth_formats::guest_of(h.format, h.conv), g, "{label}: {g:?}");
            }
            cases += 1;
        }
    }
    assert_eq!(cases, 13 * 7);
    // The named fallbacks and prices.
    assert_eq!(DepthConv::Unorm24InF32.unorm_bits(), Some(24));
    assert_eq!(DepthConv::Unorm16InF32.unorm_bits(), Some(16));
    assert_eq!(DepthConv::Unorm16InUnorm24.unorm_bits(), Some(16));
    assert_eq!([DepthConv::Unorm24InF32, DepthConv::Unorm16InF32, DepthConv::Unorm16InUnorm24].map(|c| (c.word_mapped(), c.moves(), c.guest_texel_bytes())),
        [(true, false, Some(4)), (true, true, Some(2)), (true, true, Some(2))]);
    assert!(!DepthConv::Exact.word_mapped() && !DepthConv::StencilInCombined.word_mapped());
    assert_eq!(DepthConv::Exact.unorm_bits(), None);
    assert_eq!(DepthConv::StencilInCombined.unorm_bits(), None);
    // A made-up process device report reaches the target decode: Z_24 on a device without X8_D24 is held as D32_SFLOAT.
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let regs = db(2, false, false);
    let none = depth_formats::with_made_up_offer(DepthOffer::NONE, || depth_target_spec(&regs).unwrap());
    assert_eq!((none.format, none.conv), (F::X8_D24_UNORM_PACK32, DepthConv::Exact), "no holder: the guest format stays and the bind stops by name");
    let wider = depth_formats::with_made_up_offer(DepthOffer { d32: true, ..DepthOffer::NONE }, || depth_target_spec(&regs).unwrap());
    assert_eq!((wider.format, wider.conv, wider.guest_format()), (F::D32_SFLOAT, DepthConv::Unorm24InF32, F::X8_D24_UNORM_PACK32));
    assert_eq!(target_desc(&wider, true).unwrap(), target_desc(&none, true).unwrap(), "the guest's layout is the guest element's, whatever the held format is");
    let offered = depth_formats::with_made_up_offer(DepthOffer::ALL, || depth_target_spec(&regs).unwrap());
    assert_eq!((offered.format, offered.conv), (F::X8_D24_UNORM_PACK32, DepthConv::Exact));
    // D16 with stencil on a device that offers D32S8 only holds the 16-bit guest in it: the layout still has 2 byte elements.
    let regs = db(1, true, false);
    let d16 = depth_formats::with_made_up_offer(DepthOffer { d32_s8: true, ..DepthOffer::NONE }, || depth_target_spec(&regs).unwrap());
    assert_eq!((d16.format, d16.conv), (F::D32_SFLOAT_S8_UINT, DepthConv::Unorm16InF32));
    let layout_of = |offer| depth_formats::with_made_up_offer(offer, || target_desc(&depth_target_spec(&regs).unwrap(), true).unwrap());
    assert_eq!(layout_of(DepthOffer { d32_s8: true, ..DepthOffer::NONE }), layout_of(DepthOffer::ALL), "the guest's layout does not depend on the held format");
    assert_eq!(format_table::target_depth_bytes(d16.guest_format()), Some(2));
    assert_eq!(format_table::target_depth_bytes(d16.format), Some(4));
    // With D24S8 as the only holder the 16-bit guest is held as its 24-bit unorm (covdbz5).
    let d16_24 = depth_formats::with_made_up_offer(DepthOffer { d24_s8: true, ..DepthOffer::NONE }, || depth_target_spec(&regs).unwrap());
    assert_eq!((d16_24.format, d16_24.conv, d16_24.guest_format()), (F::D24_UNORM_S8_UINT, DepthConv::Unorm16InUnorm24, F::D16_UNORM_S8_UINT));
    assert_eq!(layout_of(DepthOffer { d24_s8: true, ..DepthOffer::NONE }), layout_of(DepthOffer::ALL));
}

fn attachment_with(regs: &Regs, offer: DepthOffer) -> Result<(TargetSpec, DepthLayout), &'static str> {
    depth_formats::with_made_up_offer(offer, || attachment(regs))
}

/// Vulkan, Fundamentals, fixed-point conversion: a 24-bit unorm c is the float c / (2^24 - 1); the float returns to c. Every value, and the
/// float is the correctly rounded one (the f64 quotient rounded once to f32).
#[test]
fn covdbz4_unorm24_in_f32_round_trip_every_value() {
    let n = (1u32 << 24) - 1;
    let mut prev = -1.0f32;
    for c in 0..=n {
        let f = unorm_to_f32(c, 24);
        assert_eq!(f, (f64::from(c) / f64::from(n)) as f32, "c {c}");
        assert_eq!(f32_to_unorm(f, 24), c, "c {c}");
        assert!(f > prev, "monotonic at {c}");
        prev = f;
    }
    assert_eq!(unorm_to_f32(0, 24), 0.0);
    assert_eq!(unorm_to_f32(n, 24), 1.0);
}

#[test]
fn covdbz4_unorm16_in_f32_round_trip_every_value() {
    let n = (1u32 << 16) - 1;
    for c in 0..=n {
        let f = unorm_to_f32(c, 16);
        assert_eq!(f, (f64::from(c) / f64::from(n)) as f32, "c {c}");
        assert_eq!(f32_to_unorm(f, 16), c, "c {c}");
    }
}

/// The float to unorm direction at its edges: below 0, NaN, above 1, the denormals, exact halves (rounded up), the largest float below 1.
#[test]
fn covdbz4_f32_to_unorm_edges() {
    for bits in [16u32, 24] {
        let n = (1u32 << bits) - 1;
        for f in [0.0f32, -0.0, -1.0, f32::NEG_INFINITY, f32::NAN, f32::from_bits(1), f32::MIN_POSITIVE / 2.0, 1e-30] {
            assert_eq!(f32_to_unorm(f, bits), 0, "{f} {bits}");
        }
        for f in [1.0f32, 1.5, 100.0, f32::INFINITY, f32::MAX] {
            assert_eq!(f32_to_unorm(f, bits), n, "{f} {bits}");
        }
        // The largest float below 1 is 1 - 2^-24: times n it is within half a unit of n - 1 (24 bits) or of n (16 bits).
        let below = f64::from(f32::from_bits(1.0f32.to_bits() - 1)) * f64::from(n);
        assert_eq!(f32_to_unorm(f32::from_bits(1.0f32.to_bits() - 1), bits), below.round() as u32, "bits {bits}");
        // Just above the midpoint of c and c + 1 rounds up, just below it down (the exact midpoint is not a float).
        for c in [0u32, 1, 2, 7, 100, 1000] {
            assert_eq!(f32_to_unorm(((f64::from(c) + 0.5001) / f64::from(n)) as f32, bits), c + 1, "c {c} bits {bits}: above the midpoint rounds up");
            assert_eq!(f32_to_unorm(((f64::from(c) + 0.4999) / f64::from(n)) as f32, bits), c, "c {c} bits {bits}");
        }
        // The exact midpoint of two floats' worth: 0.5 * n is a half only for odd n times 2^-1, so the tie rule is shown on integers:
        // 2^-24 of 2^23 + ... is covered by the exhaustive round trips; here the boundary values of the table.
        assert_eq!(f32_to_unorm(0.5, bits), (n + 1) / 2, "0.5 * n = {} rounds up", f64::from(n) / 2.0);
    }
}

/// The guest transfer conversion of whole buffers: 24-bit guests are 4 byte words in the guest (the top byte 0 on the way back: Vulkan
/// Formats names those 8 bits unused), 16-bit guests 2 byte words; an `Exact` or stencil-in-combined image is not touched.
#[test]
fn covdbz4_convert_bytes_both_ways() {
    let words: Vec<u32> = vec![0, 1, 0x00_80_00_00, 0x00FF_FFFF, 0x12_34_56, 0x00_00_FF_FF];
    let guest24: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let held = convert(DepthConv::Unorm24InF32, Way::ToHeld, &guest24);
    assert_eq!(held.len(), guest24.len());
    for (i, w) in words.iter().enumerate() {
        assert_eq!(f32::from_le_bytes(held[i * 4..i * 4 + 4].try_into().unwrap()), unorm_to_f32(*w, 24));
    }
    assert_eq!(convert(DepthConv::Unorm24InF32, Way::ToGuest, &held), guest24);
    // A guest word with garbage in the top byte is held as its 24 bits and comes back with the byte 0.
    let dirty: Vec<u8> = 0xAB12_3456u32.to_le_bytes().to_vec();
    assert_eq!(convert(DepthConv::Unorm24InF32, Way::ToGuest, &convert(DepthConv::Unorm24InF32, Way::ToHeld, &dirty)), 0x0012_3456u32.to_le_bytes().to_vec());
    let guest16: Vec<u8> = [0u16, 1, 0x8000, 0xFFFF, 0x1234].iter().flat_map(|w| w.to_le_bytes()).collect();
    let held16 = convert(DepthConv::Unorm16InF32, Way::ToHeld, &guest16);
    assert_eq!(held16.len(), guest16.len() * 2);
    assert_eq!(convert(DepthConv::Unorm16InF32, Way::ToGuest, &held16), guest16);
    // The 16-bit guest held as a 24-bit unorm: the nearest 24-bit word, the top byte 0, and back (`rescale`).
    let held24 = convert(DepthConv::Unorm16InUnorm24, Way::ToHeld, &guest16);
    assert_eq!(held24.len(), guest16.len() * 2);
    for (i, c) in [0u32, 1, 0x8000, 0xFFFF, 0x1234].iter().enumerate() {
        let w = u32::from_le_bytes(held24[i * 4..i * 4 + 4].try_into().unwrap());
        assert_eq!(w, (f64::from(*c) * f64::from(0xFF_FFFFu32) / f64::from(0xFFFFu32)).round() as u32, "c {c}: the nearest 24-bit word");
        assert!(w <= 0xFF_FFFF);
    }
    assert_eq!(convert(DepthConv::Unorm16InUnorm24, Way::ToGuest, &held24), guest16);
    // A held word with garbage in the top byte reads as its 24 bits.
    assert_eq!(convert(DepthConv::Unorm16InUnorm24, Way::ToGuest, &0xAB_FF_FF_FFu32.to_le_bytes()), 0xFFFFu16.to_le_bytes().to_vec());
    for conv in [DepthConv::Exact, DepthConv::StencilInCombined] {
        for way in [Way::ToHeld, Way::ToGuest] {
            assert_eq!(convert(conv, way, &guest24), guest24, "{conv:?} {way:?}");
        }
    }
}

/// Rows COVDBZ-0002 (covdbz5), the 16-bit guest: every 16-bit word goes to the held float and back as itself, and to the held 24-bit unorm and back as
/// itself; the float is the correctly rounded c / (2^16 - 1); the 24-bit word is the nearest to c * (2^24 - 1) / (2^16 - 1).
#[test]
fn covdbz5_unorm16_round_trips_every_value_in_f32_and_unorm24() {
    let all: Vec<u8> = (0..=0xFFFFu32).flat_map(|c| (c as u16).to_le_bytes()).collect();
    for conv in [DepthConv::Unorm16InF32, DepthConv::Unorm16InUnorm24] {
        let held = convert(conv, Way::ToHeld, &all);
        assert_eq!(held.len(), all.len() * 2);
        assert_eq!(convert(conv, Way::ToGuest, &held), all, "{conv:?}: every word comes back as itself");
    }
    let n = 0xFFFFu32;
    for c in 0..=n {
        assert_eq!(unorm_to_f32(c, 16), (f64::from(c) / f64::from(n)) as f32, "float of {c}");
        let want = (f64::from(c) * f64::from(0xFF_FFFFu32) / f64::from(n)).round() as u32;
        let got = depth_formats::rescale(c, 16, 24);
        // (the f64 product is exact; a quotient at a half is the one place `round` and half-up could differ, and none of these is one: 65535 and 16777215 share the factor 255, so a half needs an odd multiple of 65535 / 2)
        assert_eq!(got, want, "24-bit word of {c}");
        assert_eq!(depth_formats::rescale(got, 24, 16), c, "and back");
    }
    // The edges and a half: rescale rounds a half up.
    assert_eq!((depth_formats::rescale(0, 16, 24), depth_formats::rescale(0xFFFF, 16, 24)), (0, 0xFF_FFFF));
    assert_eq!(depth_formats::rescale(1, 16, 16), 1);
}

/// Rows COVDBZ-0002, stencil alone: DB_Z_INFO.FORMAT 0 with DB_STENCIL_INFO.FORMAT 1 is a target with no depth plane. Held as S8_UINT where the
/// device offers it, else in the first combined format it offers with its depth aspect unused; the layout has the stencil plane only, with its own
/// extent, and the HTILE hangs on it; no depth extent is asked.
#[test]
fn covdbz4_stencil_only_binds_stencil_alone() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let all = [
        ("s8", DepthOffer::ALL, F::S8_UINT, DepthConv::Exact),
        ("d16s8", DepthOffer { s8: false, ..DepthOffer::ALL }, F::D16_UNORM_S8_UINT, DepthConv::StencilInCombined),
        ("d24s8", DepthOffer { s8: false, d16_s8: false, ..DepthOffer::ALL }, F::D24_UNORM_S8_UINT, DepthConv::StencilInCombined),
        ("d32s8", DepthOffer { d32_s8: true, ..DepthOffer::NONE }, F::D32_SFLOAT_S8_UINT, DepthConv::StencilInCombined),
    ];
    for htile in [false, true] {
        for stencil_plain in [false, true] {
            // (HTILE over a plain stencil and no depth plane covers no plane: not a surface a game makes.)
            if htile && stencil_plain {
                continue;
            }
            let mut regs = db(0, true, htile);
            set(&mut regs, 0x28044, 1 | (24 << 4) | (u32::from(stencil_plain) << 29));
            for (label, offer, held, conv) in all {
                let (t, layout) = attachment_with(&regs, offer).unwrap_or_else(|e| panic!("{label} htile {htile}: {e}"));
                assert_eq!((t.format, t.conv, t.has_depth(), t.stencil, t.guest_format()), (held, conv, false, true, F::S8_UINT), "{label}");
                // The surface's plane is the stencil's: its base and its own swizzle mode.
                assert_eq!((t.base, t.stencil_base, t.sw_mode, t.stencil_sw_mode), (super::covdbz::STENCIL_BASE_OF_DB, super::covdbz::STENCIL_BASE_OF_DB, 24, 24), "{label}");
                assert!(layout.depth.is_none() && layout.stencil.is_some(), "{label}: no depth plane");
                let s = layout.stencil.unwrap();
                assert_eq!(s.range().len, stencil_bytes(&t, ctx_reg(&regs, 0x28044), t.stencil_base).unwrap().len, "{label}");
                assert_eq!(layout.anchor(), s);
                // The HTILE hangs on the stencil plane when the stencil is tiled.
                let tiled = htile && !stencil_plain;
                assert_eq!(t.stencil_tiled, tiled, "{label}");
                if htile {
                    assert_eq!(layout.htile_plane().is_some(), tiled, "{label}");
                    assert_eq!(layout.htile_range().is_some(), tiled, "{label}");
                }
                assert!(layout.plane(DsPlane::Depth).is_err() && layout.plane(DsPlane::Stencil).is_ok());
                // The rebind of a stencil-only layout to itself is the same surface; to a combined layout it is not.
                assert_eq!(layout.check_rebind(layout), Ok(()));
                let combined = attachment_with(&db(3, true, htile), DepthOffer::ALL).unwrap().1;
                assert!(layout.check_rebind(combined).is_err() && combined.check_rebind(layout).is_err(), "{label}");
            }
        }
    }
    // Without stencil the same registers are not bound at all; and no offer holds a stencil: the bind stops by name before an image exists.
    assert_eq!(depth_target_spec(&db(0, false, false)), Err(name::TARGET_UNBOUND));
    let none = depth_formats::with_made_up_offer(DepthOffer::NONE, || depth_target_spec(&db(0, true, false)).unwrap());
    assert_eq!((none.format, none.conv), (F::S8_UINT, DepthConv::Exact));
    assert_eq!(depth_formats::with_made_up_offer(DepthOffer::NONE, || depth_formats::held(none.guest_format())), Err(DEPTH_FORMAT_UNOFFERED));
}

/// Must change nothing: with the offers the games' devices make (every format offered) the three formats the engine always made and the
/// Z_24 guests decode to the guest format with `Exact`, as before this pass.
#[test]
fn covdbz4_exact_holds_change_nothing() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    for (z, stencil, want) in [
        (1, false, F::D16_UNORM), (1, true, F::D16_UNORM_S8_UINT), (2, false, F::X8_D24_UNORM_PACK32), (2, true, F::D24_UNORM_S8_UINT),
        (3, false, F::D32_SFLOAT), (3, true, F::D32_SFLOAT_S8_UINT),
    ] {
        for offer in [DepthOffer::ALL, DepthOffer::NONE] {
            let t = depth_formats::with_made_up_offer(offer, || depth_target_spec(&db(z, stencil, false)).unwrap());
            assert_eq!((t.format, t.conv, t.has_depth()), (want, DepthConv::Exact, true), "z {z} stencil {stencil} offer {offer:?}");
        }
    }
}


/// An arena of one run of known words (the guest's memory the fills read).
struct Words {
    base: u64,
    bytes: Vec<u8>,
}

impl Arena for Words {
    fn locate(&self, _: GuestRange) -> Result<BufRef, &'static str> { Err(hole::ARENA_GAP) }
    fn read(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        let at = r.base.checked_sub(self.base).ok_or(hole::ARENA_GAP)? as usize;
        let from = self.bytes.get(at..at + out.len()).ok_or(hole::ARENA_GAP)?;
        out.copy_from_slice(from);
        Ok(())
    }
    fn save_hole(&self, _: GuestRange) -> Option<&str> { None }
    fn gpu_written(&self, _: GuestRange) -> bool { false }
}

fn depth_plan(t: TargetSpec, d: DepthLayout) -> Plan {
    let desc = target_desc(&t, true).unwrap();
    Plan {
        base: t.base, format: t.format, width: t.width, height: t.height, layers: t.layers, levels: 1,
        sw_mode: t.sw_mode, cube: false, volume: false, depth: 1, made: Made::Depth,
        layout: NativeLayout::for_game(&desc), slice_extent: None,
        start_hole: None, stencil_hole: t.stencil,
        depth_layout: Some(d), stencil_plane: None,
        view: None, dcc_saved: false, dcc_clear: None, skip_layers: 0, samples: t.samples, locations: false,
    }
}

/// Rows COVDBZ-0002, a 24-bit guest held as a float (the transfer of the arena's words into the image, the host route of a creation or refill): the
/// staged texels are the words converted (Vulkan Fundamentals, fixed-point conversion), region for region, over words with garbage in the top byte
/// and the edge values; the image held as the guest's own format stages the words untouched (must change nothing); the 16-bit guest held as a float
/// is the named stop.
#[test]
fn covdbz4_the_arena_words_of_a_held_24_bit_depth_are_staged_as_floats() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let regs = db(2, false, false);
    let (et, ed) = attachment_with(&regs, DepthOffer::ALL).unwrap();
    let (ht, hd) = attachment_with(&regs, DepthOffer { d32: true, ..DepthOffer::NONE }).unwrap();
    assert_eq!((ed.conv, hd.conv), (DepthConv::Exact, DepthConv::Unorm24InF32));
    let (exact, held) = (depth_plan(et, ed), depth_plan(ht, hd));
    let len = ed.depth.unwrap().range().len as usize;
    assert_eq!(len, hd.depth.unwrap().range().len as usize);
    let mut bytes = Vec::with_capacity(len);
    for i in 0..len / 4 {
        let w = match i % 5 { 0 => 0, 1 => 0x00FF_FFFF, 2 => 0xAB00_0001, _ => (i as u32).wrapping_mul(2_654_435_761) };
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    let arena = Words { base: et.base, bytes };
    let stage = |p: &Plan| {
        let (mut names, mut staging, mut regions) = (BTreeSet::new(), Vec::new(), Vec::new());
        let layout = p.layout.as_ref().unwrap().clone();
        let done = first_depth_upload(p, &layout, &arena, None, &mut None, false, TransferCaps::default(), &mut names, &mut staging, &mut regions);
        (done.map(|d| d.0), staging, regions)
    };
    let (done_e, staged_e, regions_e) = stage(&exact);
    let (done_h, staged_h, regions_h) = stage(&held);
    assert_eq!(done_e.as_ref().map(|d| d.len()), Ok(1));
    assert_eq!((done_h, regions_h.clone()), (done_e, regions_e.clone()));
    assert_eq!(staged_h.len(), staged_e.len());
    assert!(staged_e.chunks_exact(4).any(|w| w[3] != 0), "the words stand in the arena with a top byte");
    assert_eq!(staged_h, convert(DepthConv::Unorm24InF32, Way::ToHeld, &staged_e));
    for w in staged_h.chunks_exact(4) {
        let f = f32::from_le_bytes(w.try_into().unwrap());
        assert!((0.0..=1.0).contains(&f));
    }
    // The 16-bit guest held as a float or as a 24-bit unorm (covdbz5): the staged texels are the converted words, 4 bytes a texel, each region where
    // the rebuilt staging puts it; the image held as the guest's own format stages the 2 byte words untouched.
    for held_offer in [DepthOffer { d32_s8: true, ..DepthOffer::NONE }, DepthOffer { d24_s8: true, ..DepthOffer::NONE }] {
        let (t16, d16) = attachment_with(&db(1, true, false), held_offer).unwrap();
        let (te, de) = attachment_with(&db(1, true, false), DepthOffer::ALL).unwrap();
        assert_eq!((de.conv, d16.conv == DepthConv::Unorm16InF32 || d16.conv == DepthConv::Unorm16InUnorm24), (DepthConv::Exact, true));
        let len16 = de.depth.unwrap().range().len as usize;
        let arena16 = Words { base: te.base, bytes: (0..len16 / 2).flat_map(|i| ((i as u32).wrapping_mul(40503) as u16).to_le_bytes()).collect() };
        let stage16 = |p: &Plan| {
            let (mut names, mut staging, mut regions) = (BTreeSet::new(), Vec::new(), Vec::new());
            let layout = p.layout.as_ref().unwrap().clone();
            let done = first_depth_upload(p, &layout, &arena16, None, &mut None, false, TransferCaps::default(), &mut names, &mut staging, &mut regions);
            (done.map(|d| d.0), staging, regions)
        };
        let (done_e, staged_e, regions_e) = stage16(&depth_plan(te, de));
        let (done_h, staged_h, regions_h) = stage16(&depth_plan(t16, d16));
        assert_eq!(done_e.as_ref().map(|d| d.len()), Ok(1));
        assert_eq!(done_h, done_e);
        assert_eq!(regions_h.len(), regions_e.len());
        for (re, rh) in regions_e.iter().zip(&regions_h) {
            assert_eq!((re.mip, re.layer, re.width, re.height, re.depth), (rh.mip, rh.layer, rh.width, rh.height, rh.depth));
            let n = (re.width * re.height * re.depth) as usize;
            let guest = &staged_e[re.buffer_offset as usize..re.buffer_offset as usize + 2 * n];
            let held = &staged_h[rh.buffer_offset as usize..rh.buffer_offset as usize + 4 * n];
            assert_eq!(held, &convert(d16.conv, Way::ToHeld, guest)[..], "{:?}", d16.conv);
            assert_eq!(rh.buffer_offset % 16, 0);
        }
        assert_eq!(staged_h.len() as u64, regions_h.iter().map(depth_formats::held_bytes).sum::<u64>());
    }
}

/// The in-place conversions of a staging buffer's regions and the device jobs of the same regions: the words of each region are converted and the
/// bytes between regions (the slot padding) are not; a conversion that is not word mapped is not touched; the jobs are one a region over its words.
#[test]
fn covdbz4_region_conversions_and_their_device_jobs() {
    use crate::gpu::native_frame::gpuword::Mode;
    let mut regions = [
        Region { mip: 0, layer: 0, buffer_offset: 16, width: 3, height: 2, depth: 1 },
        Region { mip: 1, layer: 0, buffer_offset: 64, width: 1, height: 1, depth: 2 },
    ];
    let mut staging = vec![0xEEu8; 96];
    let words: [u32; 8] = [0, 1, 0x00FF_FFFF, 0x0080_0000, 0xAB12_3456, 7, 0x0012_3456, 0x00FF_0000];
    for (i, w) in words[..6].iter().enumerate() {
        staging[16 + i * 4..20 + i * 4].copy_from_slice(&w.to_le_bytes());
    }
    for (i, w) in words[6..].iter().enumerate() {
        staging[64 + i * 4..68 + i * 4].copy_from_slice(&w.to_le_bytes());
    }
    let before = staging.clone();
    assert!(depth_formats::convert_regions(DepthConv::Unorm24InF32, Way::ToHeld, &mut staging, &mut regions));
    assert_eq!(&staging[..16], &before[..16]);
    assert_eq!(&staging[40..64], &before[40..64]);
    assert_eq!(&staging[72..], &before[72..]);
    for (i, w) in words.iter().enumerate() {
        let at = if i < 6 { 16 + i * 4 } else { 64 + (i - 6) * 4 };
        assert_eq!(f32::from_le_bytes(staging[at..at + 4].try_into().unwrap()), unorm_to_f32(*w, 24), "word {i}");
    }
    assert!(depth_formats::convert_regions(DepthConv::Unorm24InF32, Way::ToGuest, &mut staging, &mut regions));
    let back = |at: usize| u32::from_le_bytes(before[at..at + 4].try_into().unwrap()) & 0x00FF_FFFF;
    for i in 0..6 {
        assert_eq!(u32::from_le_bytes(staging[16 + i * 4..20 + i * 4].try_into().unwrap()), back(16 + i * 4));
    }
    // Not word mapped: untouched, an exact or stencil-only image has nothing to convert.
    let mut same = before.clone();
    for conv in [DepthConv::Exact, DepthConv::StencilInCombined] {
        assert!(depth_formats::convert_regions(conv, Way::ToHeld, &mut same, &mut regions), "{conv:?}");
        assert_eq!(same, before);
        assert!(depth_formats::word_jobs(conv, Way::ToHeld, 0x1000, &regions).is_empty());
    }
    // A region past the end is not converted.
    let mut short = staging[..70].to_vec();
    assert!(!depth_formats::convert_regions(DepthConv::Unorm24InF32, Way::ToHeld, &mut short, &mut regions));
    let jobs = depth_formats::word_jobs(DepthConv::Unorm24InF32, Way::ToGuest, 0x1_0000_1000, &regions);
    assert_eq!(jobs.len(), 2);
    assert_eq!((jobs[0].src, jobs[0].dst, jobs[0].count, jobs[0].mode), (0x1_0000_1010, 0x1_0000_1010, 6, Mode::F32ToD24));
    assert_eq!((jobs[1].src, jobs[1].dst, jobs[1].count), (0x1_0000_1040, 0x1_0000_1040, 2));
    let up = depth_formats::word_jobs(DepthConv::Unorm24InF32, Way::ToHeld, 0, &regions);
    assert!(up.iter().all(|j| j.mode == Mode::D24ToF32));
    // The 16-bit guest (covdbz5): two bytes a texel in, four out; the regions move, each held part `held_bytes` (a multiple of 16) after the last, and the
    // jobs read the guest part (the held part's end) and write the held part; the way back is one output dword for two texels.
    for conv in [DepthConv::Unorm16InF32, DepthConv::Unorm16InUnorm24] {
        let mut guest = vec![0xEEu8; 96];
        let g16 = [0u16, 1, 0xFFFF, 0x8000, 0x1234, 7, 0xFFFE, 0x00FF];
        for (i, w) in g16[..6].iter().enumerate() {
            guest[16 + i * 2..18 + i * 2].copy_from_slice(&w.to_le_bytes());
        }
        for (i, w) in g16[6..].iter().enumerate() {
            guest[64 + i * 2..66 + i * 2].copy_from_slice(&w.to_le_bytes());
        }
        let mut moved = regions;
        assert!(depth_formats::convert_regions(conv, Way::ToHeld, &mut guest, &mut moved), "{conv:?}");
        assert_eq!((moved[0].buffer_offset, moved[1].buffer_offset, guest.len()), (0, 32, 32 + 16), "{conv:?}: 6 texels take 32 bytes, 2 take 16");
        for (i, w) in g16.iter().enumerate() {
            let at = if i < 6 { i * 4 } else { 32 + (i - 6) * 4 };
            assert_eq!(guest[at..at + 4], convert(conv, Way::ToHeld, &w.to_le_bytes())[..], "{conv:?} word {i}");
        }
        let mut short = vec![0u8; 20];
        assert!(!depth_formats::convert_regions(conv, Way::ToHeld, &mut short, &mut regions.clone()), "{conv:?}: bytes short");
        assert!(!depth_formats::convert_regions(conv, Way::ToGuest, &mut guest, &mut moved), "{conv:?}: a guest sync is on the device");
        let (up, down) = (Mode::U16ToF32, Mode::F32ToU16);
        let (up, down) = if conv == DepthConv::Unorm16InF32 { (up, down) } else { (Mode::U16ToD24, Mode::D24ToU16) };
        // The device staging of the regions as `refill_run` lays them out: held part, then the guest part.
        let held_at = [0u64, 32];
        let staged: Vec<Region> = regions.iter().zip(held_at).map(|(r, at)| Region { buffer_offset: at, ..*r }).collect();
        assert_eq!((depth_formats::extra_bytes(conv, &staged[0]), depth_formats::guest_offset(conv, &staged[0]), depth_formats::guest_offset(conv, &staged[1])), (32, 32, 48));
        let jobs = depth_formats::word_jobs(conv, Way::ToHeld, 0x1000, &staged);
        assert_eq!(jobs.iter().map(|j| (j.src, j.dst, j.count, j.mode, j.aux)).collect::<Vec<_>>(), [(0x1020, 0x1000, 6, up, 6), (0x1030, 0x1020, 2, up, 2)]);
        let jobs = depth_formats::word_jobs(conv, Way::ToGuest, 0x1000, &staged);
        assert_eq!(jobs.iter().map(|j| (j.src, j.dst, j.count, j.mode, j.aux)).collect::<Vec<_>>(), [(0x1000, 0x1020, 3, down, 6), (0x1020, 0x1030, 1, down, 2)]);
        // An odd count of texels: the last output dword holds one, `aux` says so.
        let odd = [Region { mip: 0, layer: 0, buffer_offset: 0, width: 5, height: 1, depth: 1 }];
        assert_eq!(depth_formats::word_jobs(conv, Way::ToGuest, 0, &odd).iter().map(|j| (j.count, j.aux)).collect::<Vec<_>>(), [(3, 5)]);
        assert_eq!(depth_formats::transfer_refusal(conv, false), None, "{conv:?}: the host route needs no kernel");
        assert_eq!(depth_formats::plan_format(F::D32_SFLOAT_S8_UINT, conv), F::D16_UNORM_S8_UINT);
    }
    assert_eq!(depth_formats::plan_format(F::D32_SFLOAT, DepthConv::Unorm24InF32), F::D32_SFLOAT);
    // The stops: the kernel only where the words are on the device.
    assert_eq!(depth_formats::transfer_refusal(DepthConv::Unorm24InF32, false), None);
    assert_eq!(depth_formats::transfer_refusal(DepthConv::Exact, true), None);
    assert_eq!(depth_formats::transfer_refusal(DepthConv::StencilInCombined, true), None);
}
