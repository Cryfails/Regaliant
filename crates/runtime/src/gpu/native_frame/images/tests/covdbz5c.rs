// covdbz5c, rows COVDBZ-0005, 0007, 0016, 0018: the route FAULT_ONE takes on each kind of image (`prtfault::route_of`). Sources: Vulkan Sparse
// Resources (`residencyNonResidentStrict`: a non-resident region reads "as if the resource was populated with 0"), Vulkan Fragment Operations.
use super::*;
use crate::gpu::native_frame::images::prtfault::{name as pn, pieces, route_of, Ask, Fault, Px};
use vk::CompareOp as Op;

fn one(op: Op, mirror_ok: bool) -> Ask {
    Ask { z: Some(Fault::One), z_test: true, z_compare: op, s: None, s_test: false, s_faces: [(Op::ALWAYS, 0, 0); 2], fill_ok: false, mirror_ok, more: Default::default() }
}

/// F2: the form of FAULT_ONE per route. A sparse image takes the mirror where the draw allows it and nothing else; a dense image takes the window only; a
/// plain image takes neither (a stop named for the compare that depends on z). The constant compares (ALWAYS, NEVER, LESS_OR_EQUAL, GREATER) need no form on
/// any route. Every route and every compare is checked against the rule, not the code.
#[test]
fn covdbz5c_the_route_of_the_image_decides_the_form_of_fault_one() {
    let rects = [Px { x0: 2, y0: 2, x1: 6, y1: 6 }];
    for (sparse, dense) in [(false, false), (false, true), (true, false)] {
        for mirror_ok in [false, true] {
            for op in [Op::NEVER, Op::LESS, Op::EQUAL, Op::LESS_OR_EQUAL, Op::GREATER, Op::NOT_EQUAL, Op::GREATER_OR_EQUAL, Op::ALWAYS] {
                let ask = route_of(sparse, dense, &one(op, mirror_ok));
                assert_eq!((ask.fill_ok, ask.mirror_ok), (!sparse && dense, mirror_ok && sparse), "sparse {sparse} dense {dense} mirror_ok {mirror_ok}");
                let got = pieces(8, 8, &ask, &rects, &[]);
                let constant = matches!(op, Op::NEVER | Op::LESS_OR_EQUAL | Op::GREATER | Op::ALWAYS);
                if constant {
                    // No form: pieces that pass or fail, no window, no mirror.
                    let cut = got.unwrap().unwrap();
                    assert!(cut.fills.is_empty() && !cut.mirror, "{op:?}");
                } else if sparse && mirror_ok {
                    let cut = got.unwrap().unwrap();
                    assert!(cut.mirror && cut.fills.is_empty() && cut.pieces.iter().any(|p| p.z_keep), "{op:?} mirrored");
                } else if !sparse && dense {
                    let cut = got.unwrap().unwrap();
                    assert!(!cut.mirror && cut.fills.len() == 1, "{op:?} window");
                } else {
                    assert_eq!(got, Err(pn::ONE_COMPARE), "{op:?} sparse {sparse} dense {dense} mirror_ok {mirror_ok}");
                }
            }
        }
    }
    // Must change nothing: FAULT_ZERO, FAIL and PASS take the same cut on every route (the route matters to ONE alone).
    for f in [Fault::Zero, Fault::Fail, Fault::Pass] {
        let base = Ask { z: Some(f), ..one(Op::LESS, false) };
        let first = pieces(8, 8, &route_of(true, false, &base), &rects, &[]).map(|c| c.map(|c| c.pieces));
        for (sparse, dense) in [(false, false), (false, true)] {
            assert_eq!(pieces(8, 8, &route_of(sparse, dense, &base), &rects, &[]).map(|c| c.map(|c| c.pieces)), first, "{f:?}");
        }
    }
}

/// R5, row COVDBZ-0002: the word-map kernel's 16-bit modes against the reference conversions. The CPU model of the kernel's packing (`depth_model`) gives, for
/// every 16-bit word, the held float and the held 24-bit unorm that `depth_formats::convert` (the host route and the reference of the device route) gives;
/// back to the guest, two held words pack into one output dword, an odd count leaves the last half 0 and loads nothing past it. The SPIR-V module itself
/// loads back with the new modes' constants (`covdbz4_the_word_map_module_loads_back...`); its arithmetic runs on a device only.
#[test]
fn covdbz5c_word_map_16_bit_modes_match_the_reference_conversions() {
    use crate::gpu::native_frame::images::depth_formats::{convert, DepthConv, Way};
    use rdna::kernels::word_map::{depth_model, MODE_D24_TO_U16, MODE_F32_TO_U16, MODE_U16_TO_D24, MODE_U16_TO_F32};
    let words: Vec<u16> = (0..=0xFFFFu32).map(|c| c as u16).collect();
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let dwords = |b: &[u8]| -> Vec<u32> { b.chunks(4).map(|c| { let mut w = [0u8; 4]; w[..c.len()].copy_from_slice(c); u32::from_le_bytes(w) }).collect() };
    let n = words.len() as u32;
    for (conv, to_held, to_guest) in [(DepthConv::Unorm16InF32, MODE_U16_TO_F32, MODE_F32_TO_U16), (DepthConv::Unorm16InUnorm24, MODE_U16_TO_D24, MODE_D24_TO_U16)] {
        // Guest to held: one output dword per texel.
        let held = depth_model(to_held, &dwords(&bytes), n, n);
        assert_eq!(held, dwords(&convert(conv, Way::ToHeld, &bytes)), "{conv:?} to held");
        // Held to guest: two texels per output dword; every count, odd ones included, on a prefix.
        for count in [0u32, 1, 2, 3, 4, 7, 255, 256, 257, 65535, 65536] {
            let out = depth_model(to_guest, &held, count.div_ceil(2), count);
            let want = dwords(&convert(conv, Way::ToGuest, &held[..count as usize].iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>()));
            assert_eq!(out, want, "{conv:?} to guest, {count} texels");
            // The half past an odd count is 0, so the guest's neighbouring texel is not written by a stale value.
            if count % 2 == 1 {
                assert_eq!(out.last().copied().unwrap() >> 16, 0, "{conv:?} {count}");
            }
        }
        // And the round trip is the word.
        let back = depth_model(to_guest, &held, n.div_ceil(2), n);
        assert_eq!(back, dwords(&bytes), "{conv:?} round trip");
    }
    // The module with these modes is a loadable one.
    assert!(rdna::kernels::word_map::word_map().len() > 8);
}
