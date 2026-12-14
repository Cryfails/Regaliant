// covdbz5, rows COVDBZ-0005, 0007, 0016, 0018 (second pass): the pieces of a partially resident depth or stencil plane (`images/prtfault.rs`) with no cap, for a
// span that cuts a block, for multisampled planes and for layers. Sources: Vulkan Fragment Operations (Scissor Test), Mesa `gfx103.json` (DbPRTFaultBehavior).
// Every expectation is a per-pixel model from the layout's own address function, not derived from the code under test.
use super::*;
use super::depthslice4::attachment;
use super::covdbz::db;
use crate::gpu::native_frame::images::prtfault::{name as pn, nonresident_rects, pieces, pieces_of, Ask, Fault, Px};
use crate::gpu::native_frame::issue::arena::{non_resident_of, non_resident_spans_of};
use vk::CompareOp as Op;

fn plane(format: u32, width: u32, height: u32, layers: u32) -> NativeLayout {
    NativeLayout::for_game(&SurfaceDesc { sw_mode: 24, format: format as u16, width, height, levels: 1, slices: layers, linear_pitch: None }).unwrap()
}

/// Whether the byte of pixel (x, y) (sample 0) lies in one of `spans`, by the layout's own address.
fn in_spans(l: &NativeLayout, base: u64, layer: u32, x: u32, y: u32, spans: &[(u64, u64)]) -> bool {
    let at = match l.msaa.as_deref() {
        Some(ms) => ms.offset(layer, x, y, 0),
        None => l.offset(0, layer, x, y),
    };
    let byte = base + at;
    spans.iter().any(|&(s, e)| s <= byte && byte < e)
}

/// The rectangles are disjoint and their pixels are exactly the model's.
fn check(l: &NativeLayout, base: u64, layer: u32, spans: &[(u64, u64)], what: &str) {
    let rects = nonresident_rects(l, base, layer, spans).unwrap_or_else(|e| panic!("{what}: {e}"));
    let (w, h) = (l.mips[0].texel_w, l.mips[0].texel_h);
    let mut seen = vec![0u8; (w * h) as usize];
    for r in &rects {
        assert!(r.x0 < r.x1 && r.y0 < r.y1 && r.x1 <= w && r.y1 <= h, "{what}: {r:?}");
        for y in r.y0..r.y1 {
            for x in r.x0..r.x1 {
                seen[(y * w + x) as usize] += 1;
            }
        }
    }
    for y in 0..h {
        for x in 0..w {
            let want = u8::from(in_spans(l, base, layer, x, y, spans));
            assert_eq!(seen[(y * w + x) as usize], want, "{what}: pixel ({x}, {y})");
        }
    }
}

/// A span that cuts a block (a page of it, a 256 byte part of it, an odd byte range) is refined to the pixels whose byte lies in the span, for the 4 byte
/// plane and the 1 byte plane; whole-block spans stay whole rectangles.
#[test]
fn covdbz5_unaligned_spans_refine_to_pixels() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let base = 0x40_0000u64;
    for (what, l) in [("d32", plane(56, 200, 150, 1)), ("s8", plane(1, 300, 260, 1))] {
        let block = 1u64 << l.block_log2;
        for spans in [
            vec![(base, base + 0x1000)],
            vec![(base + 0x1000, base + 0x2000), (base + block + 0x400, base + block + 0x500)],
            vec![(base + 0x100, base + 0x200)],
            vec![(base + 0x123, base + 0x777)],
            vec![(base + block / 2, base + block + block / 2)],
            vec![(base, base + 0x40), (base + 0x80, base + 0xC0), (base + 0x4000, base + 0x4040)],
        ] {
            check(&l, base, 0, &spans, what);
        }
    }
    // A whole block is one rectangle still.
    let l = plane(56, 400, 300, 1);
    assert_eq!(nonresident_rects(&l, base, 0, &[(base, base + (1 << l.block_log2))]), Ok(vec![Px { x0: 0, y0: 0, x1: 128, y1: 128 }]));
}

/// Multisampled planes (2, 4 and 8 samples): the pixel's address is the multisampled layout's, and the block index comes from (x, y) only.
#[test]
fn covdbz5_msaa_rects_every_sample_count() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let base = 0x80_0000u64;
    for frags in [2u32, 4, 8] {
        let l = NativeLayout::for_game_msaa(&SurfaceDesc { sw_mode: 24, format: 56, width: 96, height: 80, levels: 1, slices: 1, linear_pitch: None }, frags).unwrap();
        let block = 1u64 << l.block_log2;
        for spans in [
            vec![],
            vec![(base, base + block)],
            vec![(base, base + 0x1000)],
            vec![(base + 0x300, base + 0x9A0)],
            vec![(base + block / 2, base + block + 0x1000)],
        ] {
            check(&l, base, 0, &spans, &format!("{frags} samples {spans:?}"));
        }
    }
}

struct Nonres(Vec<(u64, u64)>);
impl Arena for Nonres {
    fn locate(&self, _: GuestRange) -> Result<BufRef, &'static str> { Err(hole::ARENA_GAP) }
    fn read(&self, _: GuestRange, _: &mut [u8]) -> Result<(), &'static str> { Err(hole::ARENA_GAP) }
    fn save_hole(&self, _: GuestRange) -> Option<&str> { None }
    fn non_resident(&self, r: GuestRange) -> bool { non_resident_of(&self.0, r) }
    fn non_resident_spans(&self, r: GuestRange) -> Vec<(u64, u64)> { non_resident_spans_of(&self.0, r) }
}

/// Layers: the rectangles of every layer a draw asks must agree. A draw that exports no layer asks the base layer only, so a missing page in another layer
/// does not stop it; one that asks both is `target_prt_fault_layers_differ`.
#[test]
fn covdbz5_layers_unlayered_asks_the_base_and_layered_must_agree() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let regs = db(3, false, false);
    let (_, dl) = attachment(&regs).unwrap();
    let zp = dl.depth.unwrap();
    let zl = zp.raw_db_layout(DsPlane::Depth, false).unwrap();
    let base = zp.range().base;
    // The base layer's one block is missing, the second layer's is not.
    let at = zl.offset(0, 0, 0, 0);
    let missing = Nonres(vec![(base + (at & !((1 << zl.block_log2) - 1)), base + (at & !((1 << zl.block_log2) - 1)) + (1 << zl.block_log2))]);
    let a = Ask { z: Some(Fault::Pass), z_test: true, z_compare: Op::LESS, s: None, s_test: false, s_faces: [(Op::ALWAYS, 0, 0); 2], fill_ok: false, mirror_ok: false, more: Default::default() };
    assert!(pieces_of(dl, 1, &missing, (0, 1), &a).unwrap().is_some(), "the base layer alone is cut");
    assert_eq!(pieces_of(dl, 1, &missing, (1, 1), &a), Ok(None), "another layer alone has no missing page");
    assert_eq!(pieces_of(dl, 1, &missing, (0, 2), &a), Err(pn::LAYERS_DIFFER));
}

/// No cap: the draw is cut into as many pieces as the pixels need, each pass piece and each resident piece separately; the extra draws are the count.
#[test]
fn covdbz5_many_pieces_are_drawn_and_counted() {
    let a = Ask { z: Some(Fault::Pass), z_test: true, z_compare: Op::LESS, s: None, s_test: false, s_faces: [(Op::ALWAYS, 0, 0); 2], fill_ok: false, mirror_ok: false, more: Default::default() };
    // 40 x 40 chequerboard of single pages: every cell its own piece, 1600 pieces, 1599 draws beyond the first.
    let rects: Vec<Px> = (0..40).flat_map(|y| (0..40).filter(move |x| (x + y) % 2 == 0).map(move |x| Px { x0: x, y0: y, x1: x + 1, y1: y + 1 })).collect();
    let cut = pieces(40, 40, &a, &rects, &[]).unwrap().unwrap();
    assert_eq!((cut.pieces.len(), cut.extra_draws()), (1600, 1599));
    // The pieces tile the surface exactly once.
    let mut seen = vec![0u8; 1600];
    for p in &cut.pieces {
        for y in p.rect.y0..p.rect.y1 {
            for x in p.rect.x0..p.rect.x1 {
                seen[(y * 40 + x) as usize] += 1;
            }
        }
    }
    assert!(seen.iter().all(|&n| n == 1));
}

/// The stencil faces that differ (covdbz5): per face the constant result, no window and no mirror; the draw's own planes elsewhere are untouched.
#[test]
fn covdbz5_stencil_faces_that_differ_are_a_constant_per_face() {
    let a = Ask {
        z: None, z_test: false, z_compare: Op::ALWAYS, s: Some(Fault::One), s_test: true,
        // front: EQUAL 0xFF against 0xFF (true), back: LESS 0xFF against 0xFF (false).
        s_faces: [(Op::EQUAL, 0xFF, 0xFF), (Op::LESS, 0xFF, 0xFF)], fill_ok: false, mirror_ok: false, more: Default::default(),
    };
    let cut = pieces(8, 8, &a, &[], &[Px { x0: 2, y0: 2, x1: 6, y1: 6 }]).unwrap().unwrap();
    assert!(cut.fills.is_empty() && !cut.mirror);
    let faced: Vec<_> = cut.pieces.iter().filter(|p| p.s_faces.is_some()).collect();
    assert_eq!(faced.len(), 1);
    assert_eq!((faced[0].rect, faced[0].s_faces), (Px { x0: 2, y0: 2, x1: 6, y1: 6 }, Some([true, false])));
}
