// covdbz4, rows COVDBZ-0005, 0007, 0016, 0018: the fault behaviour of a partially resident depth or stencil plane on a page that is not resident
// (`images/prtfault.rs`). Sources: Mesa `gfx103.json` and PAL `gfx9_plus_merged_enum.h` (DbPRTFaultBehavior: the four names), Vulkan Fragment Operations
// (Scissor Test, Depth Comparison, Stencil Comparison Operators), Vulkan Controlling the Viewport (z in [0, 1]). The meaning of each value is the best
// evidence (owner G391), named in the module.
use super::*;
use super::covdbz::db;
use super::depthslice4::attachment;
use crate::gpu::native_frame::images::prtfault::{name as pn, nonresident_rects, pieces, pieces_of, Ask, Cut, Fault, Fill, Piece, Px};
use crate::gpu::native_frame::issue::arena::{non_resident_of, non_resident_spans_of};
use vk::CompareOp as Op;

fn d32(width: u32, height: u32, layers: u32) -> NativeLayout {
    NativeLayout::for_game(&SurfaceDesc { sw_mode: 24, format: 56, width, height, levels: 1, slices: layers, linear_pitch: None }).unwrap()
}

/// The guest bytes of the block (bx, by) of `layer`: (start, end).
fn block_span(l: &NativeLayout, base: u64, layer: u32, bx: u32, by: u32) -> (u64, u64) {
    let at = l.offset(0, layer, bx * l.block_w, by * l.block_h);
    let bytes = 1u64 << l.block_log2;
    let start = base + (at & !(bytes - 1));
    (start, start + bytes)
}

fn px(x0: u32, y0: u32, x1: u32, y1: u32) -> Px {
    Px { x0, y0, x1, y1 }
}

/// Rows 0005, 0007, 0016, 0018: the non-resident bytes of a plane become pixel rectangles of its blocks, merged, clipped to the image, layer by layer;
/// a block a span cuts and a multisampled plane are the named stops. Every case is written out here, not derived from the code under test.
#[test]
fn covdbz4_prt_rects_from_spans() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let l = d32(400, 300, 2);
    assert_eq!((l.block_w, l.block_h, l.block_log2), (128, 128, 16), "a 64 KiB block of 4 byte elements is 128 x 128 pixels");
    let base = 0x40_0000u64;
    let span = |layer, bx, by| block_span(&l, base, layer, bx, by);
    let rects = |spans: &[(u64, u64)], layer| nonresident_rects(&l, base, layer, spans);
    assert_eq!(rects(&[], 0), Ok(vec![]));
    assert_eq!(rects(&[span(0, 1, 1)], 0), Ok(vec![px(128, 128, 256, 256)]));
    // Blocks of a row join, blocks of a column join, a square is one rectangle, an L is two.
    assert_eq!(rects(&[span(0, 1, 1), span(0, 2, 1)], 0), Ok(vec![px(128, 128, 384, 256)]));
    assert_eq!(rects(&[span(0, 1, 0), span(0, 1, 1)], 0), Ok(vec![px(128, 0, 256, 256)]));
    assert_eq!(rects(&[span(0, 0, 0), span(0, 1, 0), span(0, 0, 1), span(0, 1, 1)], 0), Ok(vec![px(0, 0, 256, 256)]));
    assert_eq!(rects(&[span(0, 0, 0), span(0, 1, 0), span(0, 0, 1)], 0), Ok(vec![px(0, 0, 256, 128), px(0, 128, 128, 256)]));
    // The last block column and row are cut to the image (400 x 300).
    assert_eq!(rects(&[span(0, 3, 2)], 0), Ok(vec![px(384, 256, 400, 300)]));
    // A span of the other layer is not this layer's, and each layer has its own.
    assert_eq!(rects(&[span(1, 1, 1)], 0), Ok(vec![]));
    assert_eq!(rects(&[span(1, 1, 1)], 1), Ok(vec![px(128, 128, 256, 256)]));
    // One span over several blocks (the arena gives merged spans).
    let (a, b) = (span(0, 0, 2).0, span(0, 3, 2).1);
    let run = nonresident_rects(&l, base, 0, &[(a.min(span(0, 3, 2).0), b.max(span(0, 0, 2).1))]).unwrap();
    assert_eq!(run.iter().map(|r| (r.y0, r.y1)).collect::<Vec<_>>(), [(256, 300)].repeat(run.len()), "{run:?}");
    // A span that cuts a block (half of it, or a page of it) is refined to the pixels whose byte is in the span (covdbz5, `covdbz5_unaligned_spans_refine_to_pixels`
    // has the per-pixel model): a cut is never a stop now, and a half block is not a whole rectangle.
    let (s, e) = span(0, 1, 1);
    for cut in [(s, s + 0x8000), (s + 0x4000, e), (s + 0x4000, e + 0x4000)] {
        let got = rects(&[cut], 0).unwrap();
        assert!(!got.is_empty() && got.iter().all(|r| r.x0 >= 128 && r.y0 >= 128 && r.x1 <= 384 && r.y1 <= 256), "{cut:?} {got:?}");
    }
    // A multisampled plane takes its rectangles from the multisampled layout (covdbz5, `covdbz5_msaa_rects_every_sample_count`): no span, no rectangle.
    let ms = NativeLayout::for_game_msaa(&SurfaceDesc { sw_mode: 24, format: 56, width: 64, height: 64, levels: 1, slices: 1, linear_pitch: None }, 4).unwrap();
    assert_eq!(nonresident_rects(&ms, base, 0, &[]), Ok(vec![]));
    // The 1 byte plane of the stencil has 256 x 256 blocks.
    let s8 = NativeLayout::for_game(&SurfaceDesc { sw_mode: 24, format: 1, width: 500, height: 300, levels: 1, slices: 1, linear_pitch: None }).unwrap();
    assert_eq!((s8.block_w, s8.block_h), (256, 256));
    assert_eq!(nonresident_rects(&s8, base, 0, &[block_span(&s8, base, 0, 1, 0)]), Ok(vec![px(256, 0, 500, 256)]));
}

fn ask(z: Option<Fault>, z_test: bool, z_compare: Op, s: Option<Fault>, s_test: bool, face: (Op, u32, u32)) -> Ask {
    Ask { z, z_test, z_compare, s, s_test, s_faces: [face; 2], fill_ok: false, mirror_ok: false, more: Default::default() }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Eff {
    No,
    Fail,
    Pass,
    One,
    /// The stencil faces differ: per face the constant result.
    Faces([bool; 2]),
}

/// The effect of a plane's behaviour on a draw, written out (rows 0005 to 0018): None where the value has no form here.
fn expected_z(f: Option<Fault>, test: bool, op: Op, fill: bool) -> Result<Eff, &'static str> {
    // (`fill`: the image has a window or the draw allows the mirrored compare.)
    match (f, test) {
        (None, _) | (_, false) | (Some(Fault::Zero), _) => Ok(Eff::No),
        (Some(Fault::Fail), _) => Ok(Eff::Fail),
        (Some(Fault::Pass), _) => Ok(Eff::Pass),
        // z <op> 1.0 for z in [0, 1].
        (Some(Fault::One), _) => match op {
            Op::ALWAYS | Op::LESS_OR_EQUAL => Ok(Eff::Pass),
            Op::NEVER | Op::GREATER => Ok(Eff::Fail),
            _ if fill => Ok(Eff::One),
            _ => Err(pn::ONE_COMPARE),
        },
    }
}

fn expected_s(f: Option<Fault>, test: bool, faces: [(Op, u32, u32); 2], fill: bool) -> Result<Eff, &'static str> {
    match (f, test) {
        (None, _) | (_, false) | (Some(Fault::Zero), _) => Ok(Eff::No),
        (Some(Fault::Fail), _) => Ok(Eff::Fail),
        (Some(Fault::Pass), _) => Ok(Eff::Pass),
        (Some(Fault::One), _) => {
            // The plane reads 0xFF: `reference & mask` against `0xFF & mask`, both as numbers.
            let result = |(op, reference, mask): (Op, u32, u32)| {
                let (r, v) = (reference & mask, mask & 0xFF);
                match op {
                    Op::NEVER => false,
                    Op::LESS => r < v,
                    Op::EQUAL => r == v,
                    Op::LESS_OR_EQUAL => r <= v,
                    Op::GREATER => r > v,
                    Op::NOT_EQUAL => r != v,
                    Op::GREATER_OR_EQUAL => r >= v,
                    _ => true,
                }
            };
            match (result(faces[0]), result(faces[1])) {
                (true, true) => Ok(Eff::Pass),
                (false, false) => Ok(Eff::Fail),
                (f, b) => Ok(Eff::Faces([f, b])),
            }
        }
    }
}

const ALL_OPS: [Op; 8] = [Op::NEVER, Op::LESS, Op::EQUAL, Op::LESS_OR_EQUAL, Op::GREATER, Op::NOT_EQUAL, Op::GREATER_OR_EQUAL, Op::ALWAYS];
const FAULTS: [Option<Fault>; 5] = [None, Some(Fault::Zero), Some(Fault::One), Some(Fault::Fail), Some(Fault::Pass)];

/// Rows 0005, 0007, 0016, 0018: every value of each plane (none, ZERO, ONE, FAIL, PASS) with its test on and off, over every depth compare and a spread
/// of stencil compares (the two faces alike and different), with and without an image that can hold the value one, against rectangles that overlap,
/// touch and sit apart: each pixel is in exactly one piece unless a failing page drops it, a piece forces exactly the tests its pixel's pages pass, the
/// pixels that read one are exactly the fills, and a draw nothing of which changes is no cut at all (must change nothing).
#[test]
fn covdbz4_prt_pieces_every_value_against_a_per_pixel_model() {
    let (w, h) = (12u32, 10u32);
    let z_rects = [px(2, 1, 7, 5), px(5, 4, 10, 9)];
    let s_rects = [px(4, 2, 9, 7), px(0, 8, 3, 10)];
    let faces = [(Op::EQUAL, 0xFFu32, 0xFFu32), (Op::EQUAL, 0x7F, 0xFF), (Op::LESS, 0xFE, 0xFF), (Op::GREATER, 0x00, 0xFF), (Op::NOT_EQUAL, 0x10, 0x0F), (Op::ALWAYS, 0, 0), (Op::GREATER_OR_EQUAL, 0, 0)];
    let face_pairs: Vec<[(Op, u32, u32); 2]> = faces.iter().map(|f| [*f; 2]).chain([[faces[0], faces[1]], [faces[2], faces[3]], [faces[5], faces[1]]]).collect();
    let (mut cases, mut cut, mut filled) = (0, 0, 0);
    for (fill_ok, mirror_ok) in [(false, false), (true, false), (false, true), (true, true)] {
        for z in FAULTS {
            for z_test in [false, true] {
                for z_compare in ALL_OPS {
                    for s in FAULTS {
                        for s_test in [false, true] {
                            for pair in &face_pairs {
                                let a = Ask { z, z_test, z_compare, s, s_test, s_faces: *pair, fill_ok, mirror_ok, more: Default::default() };
                                let got = pieces(w, h, &a, &z_rects, &s_rects);
                                let (ze, se) = (expected_z(z, z_test, z_compare, fill_ok || mirror_ok), expected_s(s, s_test, *pair, true));
                                cases += 1;
                                let (ze, se) = match (ze, se) {
                                    (Err(e), _) | (_, Err(e)) => {
                                        assert_eq!(got, Err(e), "{a:?}");
                                        continue;
                                    }
                                    (Ok(z), Ok(s)) => (z, s),
                                };
                                let got = got.unwrap_or_else(|e| panic!("{a:?}: {e}"));
                                if ze == Eff::No && se == Eff::No {
                                    assert_eq!(got, None, "nothing acts: the draw is not cut {a:?}");
                                    continue;
                                }
                                cut += 1;
                                let got = got.unwrap();
                                // The compare is mirrored where the draw allows it (nothing is filled); else the window holds the one where the image has one.
                                let want_fills: Vec<Fill> = z_rects.iter().filter(|_| ze == Eff::One && fill_ok && !mirror_ok).map(|&rect| Fill { stencil: false, rect }).collect();
                                filled += usize::from(!want_fills.is_empty());
                                assert_eq!(got.fills, want_fills, "{a:?}");
                                assert_eq!(got.mirror, ze == Eff::One && mirror_ok, "{a:?}");
                                assert_eq!(got.acts, [ze != Eff::No, se != Eff::No], "{a:?}");
                                for y in 0..h {
                                    for x in 0..w {
                                        let (zin, sin) = (z_rects.iter().any(|r| r.x0 <= x && x < r.x1 && r.y0 <= y && y < r.y1), s_rects.iter().any(|r| r.x0 <= x && x < r.x1 && r.y0 <= y && y < r.y1));
                                        let (zeff, seff) = (if zin { ze } else { Eff::No }, if sin { se } else { Eff::No });
                                        let drop = zeff == Eff::Fail || seff == Eff::Fail;
                                        let hits: Vec<&Piece> = got.pieces.iter().filter(|p| p.rect.x0 <= x && x < p.rect.x1 && p.rect.y0 <= y && y < p.rect.y1).collect();
                                        if drop {
                                            assert!(hits.is_empty(), "({x},{y}) fails but is drawn {a:?}");
                                        } else {
                                            assert_eq!(hits.len(), 1, "({x},{y}) is in {} pieces {a:?}", hits.len());
                                            let faces = match seff { Eff::Faces(f) => Some(f), _ => None };
                                            assert_eq!((hits[0].z_pass, hits[0].s_pass, hits[0].z_keep, hits[0].s_faces), (zeff == Eff::Pass, seff == Eff::Pass, zeff == Eff::One, faces), "({x},{y}) {a:?}");
                                        }
                                    }
                                }
                                for p in &got.pieces {
                                    assert!(p.rect.x0 < p.rect.x1 && p.rect.y0 < p.rect.y1 && p.rect.x1 <= w && p.rect.y1 <= h, "{p:?}");
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    assert_eq!(cases, 4 * 5 * 2 * 8 * 5 * 2 * 10);
    assert!(cut > 2000 && filled > 100, "{cut} {filled}");
    // Every pixel failing is the one empty piece list (a draw with nothing to draw), not no cut.
    let all = pieces(4, 4, &ask(Some(Fault::Fail), true, Op::LESS, None, false, (Op::ALWAYS, 0, 0)), &[px(0, 0, 4, 4)], &[]);
    assert_eq!(all, Ok(Some(Cut { pieces: vec![], fills: vec![], mirror: false, acts: [true, false] })));
    // Only rectangles of a plane whose effect acts count: a plane with test off has none, whatever its rectangles.
    assert_eq!(pieces(4, 4, &ask(Some(Fault::Fail), false, Op::LESS, None, false, (Op::ALWAYS, 0, 0)), &[px(0, 0, 4, 4)], &[]), Ok(None));
    // Equal neighbours merge: one rectangle that two planes both pass is one piece, with the pixels around it in four more.
    let one = pieces(8, 8, &ask(Some(Fault::Pass), true, Op::LESS, Some(Fault::Pass), true, (Op::ALWAYS, 0, 0)), &[px(2, 2, 6, 6)], &[px(2, 2, 6, 6)]).unwrap().unwrap().pieces;
    assert_eq!(one.iter().filter(|p| p.z_pass && p.s_pass).count(), 1);
    assert_eq!(one.len(), 5, "the pixels around it (4 bands) and the rectangle itself: {one:?}");
    // FAULT_ONE with the window: the pixels that read one are a piece of their own that keeps the compare and drops the writes, the pixels around
    // them are the draw as it was, and the rectangle is what the window holds.
    let filled = pieces(8, 8, &Ask { fill_ok: true, ..ask(Some(Fault::One), true, Op::LESS, None, false, (Op::ALWAYS, 0, 0)) }, &[px(2, 2, 6, 6)], &[]).unwrap().unwrap();
    assert_eq!(filled.fills, vec![Fill { stencil: false, rect: px(2, 2, 6, 6) }]);
    assert_eq!((filled.acts, filled.mirror), ([true, false], false));
    let kept: Vec<&Piece> = filled.pieces.iter().filter(|p| p.z_keep).collect();
    assert_eq!(kept.len(), 1);
    assert_eq!((kept[0].rect, kept[0].z_pass, kept[0].s_pass, kept[0].s_faces), (px(2, 2, 6, 6), false, false, None));
    // Where the draw allows the mirrored compare the same pieces are it: no fills.
    let mirrored = pieces(8, 8, &Ask { mirror_ok: true, ..ask(Some(Fault::One), true, Op::LESS, None, false, (Op::ALWAYS, 0, 0)) }, &[px(2, 2, 6, 6)], &[]).unwrap().unwrap();
    assert_eq!((mirrored.fills.len(), mirrored.mirror, mirrored.pieces.clone()), (0, true, filled.pieces.clone()));
    assert_eq!(filled.pieces.len(), 5, "the rectangle and the four bands around it");
    assert_eq!(filled.extra_draws(), 4);
}

/// The cap is gone (covdbz5): a draw is issued once per piece however many there are, every draw beyond the first is counted. A chequerboard of 1 x 1
/// pages in a 17 x 17 area is 145 pass pieces and 144 resident ones, both as many as the model says.
#[test]
fn covdbz4_prt_pieces_over_the_cap_are_named() {
    let rects: Vec<Px> = (0..17).flat_map(|y| (0..17).filter(move |x| (x + y) % 2 == 0).map(move |x| px(x, y, x + 1, y + 1))).collect();
    let a = ask(Some(Fault::Pass), true, Op::LESS, None, false, (Op::ALWAYS, 0, 0));
    let cut = pieces(17, 17, &a, &rects, &[]).unwrap().unwrap();
    assert_eq!(cut.pieces.len(), 17 * 17, "every cell is its own piece");
    assert_eq!(cut.pieces.iter().filter(|p| p.z_pass).count(), 145);
    assert_eq!(cut.extra_draws(), 17 * 17 - 1);
    // The fills are not capped either.
    let one = Ask { fill_ok: true, ..ask(Some(Fault::One), true, Op::LESS, None, false, (Op::ALWAYS, 0, 0)) };
    let cut = pieces(17, 17, &one, &rects, &[]).unwrap().unwrap();
    assert_eq!((cut.fills.len(), cut.pieces.iter().filter(|p| p.z_keep).count()), (145, 145));
    // Without a window and without the mirrored compare the ONE against a compare that depends on z is the stop it was.
    assert_eq!(pieces(17, 17, &Ask { fill_ok: false, ..one }, &rects, &[]), Err(pn::ONE_COMPARE));
}

/// Rows 0005 to 0018 on a real depth layout: both planes of a 64 x 64 surface (two layers asked), an arena that gives the non-resident spans. A draw whose
/// planes ask nothing of a page, an arena with no missing page, a plane of fault ZERO and a layer set that differ are each the answer the rule gives.
#[test]
fn covdbz4_prt_pieces_of_a_depth_surface() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let regs = db(3, true, false);
    let (t, dl) = attachment(&regs).unwrap();
    assert_eq!((t.width, t.height), (64, 64));
    let zp = dl.depth.unwrap();
    let zl = zp.raw_db_layout(DsPlane::Depth, false).unwrap();
    // 64 x 64 D32 is one 128 x 128 block: the whole plane is the one block, wholly in or out.
    let (zs, ze) = block_span(&zl, zp.range().base, 0, 0, 0);
    struct Nonres(Vec<(u64, u64)>);
    impl Arena for Nonres {
        fn locate(&self, _: GuestRange) -> Result<BufRef, &'static str> { Err(hole::ARENA_GAP) }
        fn read(&self, _: GuestRange, _: &mut [u8]) -> Result<(), &'static str> { Err(hole::ARENA_GAP) }
        fn save_hole(&self, _: GuestRange) -> Option<&str> { None }
        fn non_resident(&self, r: GuestRange) -> bool { non_resident_of(&self.0, r) }
        fn non_resident_spans(&self, r: GuestRange) -> Vec<(u64, u64)> { non_resident_spans_of(&self.0, r) }
    }
    let a = |z, s| ask(z, true, Op::LESS, s, true, (Op::ALWAYS, 0, 0));
    let missing = Nonres(vec![(zs, ze)]);
    let present = Nonres(Vec::new());
    // PASS on the depth plane over its one missing block: the whole 64 x 64 is one piece forcing the depth test.
    let got = pieces_of(dl, 1, &missing, (0, 1), &a(Some(Fault::Pass), None)).unwrap().unwrap();
    assert_eq!(got.pieces, vec![Piece { rect: px(0, 0, 64, 64), z_pass: true, s_pass: false, z_keep: false, s_faces: None, z_fail: false, s_fail: false }]);
    // FAIL: nothing of the draw is drawn.
    assert_eq!(pieces_of(dl, 1, &missing, (0, 1), &a(Some(Fault::Fail), None)), Ok(Some(Cut { pieces: vec![], fills: vec![], mirror: false, acts: [true, false] })));
    // ONE against LESS (not constant): a stop without an image that can hold the value, the fill with one.
    assert_eq!(pieces_of(dl, 1, &missing, (0, 1), &a(Some(Fault::One), None)), Err(pn::ONE_COMPARE));
    let fillable = Ask { fill_ok: true, ..a(Some(Fault::One), None) };
    let got = pieces_of(dl, 1, &missing, (0, 1), &fillable).unwrap().unwrap();
    assert_eq!(got.fills, vec![Fill { stencil: false, rect: px(0, 0, 64, 64) }]);
    // ZERO, or a missing page on a plane that does not ask, or no page missing: the draw is not cut.
    assert_eq!(pieces_of(dl, 1, &missing, (0, 1), &a(Some(Fault::Zero), None)), Ok(None));
    assert_eq!(pieces_of(dl, 1, &missing, (0, 1), &a(None, Some(Fault::Fail))), Ok(None), "the stencil plane has no missing page");
    assert_eq!(pieces_of(dl, 1, &present, (0, 1), &a(Some(Fault::Fail), Some(Fault::Fail))), Ok(None));
    // Two layers asked where only layer 0 is missing: the layers differ (the surface has one layer here, so the second layer is outside it).
    assert!(pieces_of(dl, 1, &missing, (0, 2), &a(Some(Fault::Pass), None)).is_err());
}
