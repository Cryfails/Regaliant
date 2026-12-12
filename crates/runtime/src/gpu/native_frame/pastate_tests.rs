//! Tests of the covpa part: the rasterizer, viewport, clip and scissor state rows (PA_*). Each test drives every value of its field
//! and the game's own words, with a case that must change nothing.

use super::drawstate::{self as ds, Kind, Need};
use super::pastate;
use super::regs::{Regs, Space};
use ash::vk;

fn set(r: &mut Regs, a: u32, v: u32) {
    r.set(Space::Ctx, (a - 0x28000) / 4, v);
}

/// Every `Kind::Is` field at its wanted value (what a draw that passes the raster table holds), and the guard band at 1.0.
fn baseline() -> Regs {
    let mut r = Regs::new();
    for f in ds::FIELDS {
        if let Kind::Is(v) = f.kind {
            let cur = r.ctx[((f.addr - 0x28000) / 4) as usize];
            set(&mut r, f.addr, cur | v << f.lo);
        }
    }
    for a in [0x28BE8, 0x28BEC, 0x28BF0, 0x28BF4] {
        set(&mut r, a, 1f32.to_bits());
    }
    r
}

fn field(row: &str) -> &'static ds::Field {
    ds::FIELDS.iter().find(|f| f.row == row).unwrap_or_else(|| panic!("{row} is in the table"))
}

fn put(r: &mut Regs, f: &ds::Field, v: u32) {
    let mask = (if f.bits >= 32 { !0 } else { (1u32 << f.bits) - 1 }) << f.lo;
    let cur = r.ctx[((f.addr - 0x28000) / 4) as usize];
    set(r, f.addr, cur & !mask | (v << f.lo) & mask);
}

/// Row 65, PA_CL_VS_OUT_CNTL.USE_VTX_VRS_RATE (bit 28): the rate the vertex stage exports reaches the draw only through
/// PA_CL_VRS_CNTL.VERTEX_RATE_COMBINER_MODE, which RADV sets to PASSTHRU (0) for Vulkan's KEEP combiner (`radv_emit_fragment_shading_rate`, r6c
/// radv_cmd_buffer.c 4876..4885: "VERTEX_RATE_COMBINER_MODE controls the combiner mode between the draw rate and the vertex rate") and to OVERRIDE
/// only where "the VRS rate output overrides GE_VRS_RATE" (4803..4826). The table holds that mode at 0, so with the bit set the export changes
/// nothing; every other mode is the table's named refusal.
#[test]
fn covpa_vrs_rate_is_kept_under_passthru() {
    for bit in [false, true] {
        let vs_out = u32::from(bit) << 28;
        for lines in [false, true] {
            assert_eq!(ds::assembly(0, 0, vs_out, 0, 0xFFFF, lines), Ok(()), "bit {bit} lines {lines}");
        }
        let mode = field("ctx-0640");
        assert_eq!((mode.addr, mode.lo, mode.bits, mode.kind), (0x28848, 0, 3, Kind::Is(0)));
        for m in 0..8u32 {
            let mut r = baseline();
            set(&mut r, 0x2881C, vs_out);
            put(&mut r, mode, m);
            let want = if m == 0 { Ok(()) } else { Err("raster_state:PA_CL_VRS_CNTL.VERTEX_RATE_COMBINER_MODE") };
            assert_eq!(ds::raster_registers(&r, false, false), want, "bit {bit} mode {m}");
        }
    }
    // The game's words (VS_OUT_CNTL 0 and 0x01240000) are the same before and after.
    for word in [0, 0x0124_0000] {
        assert_eq!(ds::assembly(0x1000248, 0, word, 0, 0xFFFF, false), Ok(()));
    }
}

/// Row 88, PA_SC_MODE_CNTL_1.OUT_OF_ORDER_PRIMITIVE_ENABLE (bit 27): RADV sets it only for VK_AMD_rasterization_order RELAXED (`uses_out_of_order_rast`),
/// which "specifies that operations for each primitive in a subpass may not occur in primitive order" (Vulkan, VkRasterizationOrderAMD), and strict
/// order is one order that allows; the field is `Kind::Free` and both values give the same result.
#[test]
fn covpa_out_of_order_is_free() {
    let f = field("ctx-0726");
    assert_eq!((f.addr, f.lo, f.bits, f.kind), (0x28A4C, 27, 1, Kind::Free));
    for v in 0..2 {
        let mut r = baseline();
        put(&mut r, f, v);
        assert_eq!(ds::raster_registers(&r, true, true), Ok(()), "value {v}");
        assert_eq!(ds::raster_registers(&r, false, false), Ok(()), "value {v}");
    }
    // The game's word PA_SC_MODE_CNTL_1 0x06020000 (bit 27 is clear) changes nothing.
    let mut r = baseline();
    set(&mut r, 0x28A4C, 0x0602_0000);
    assert_eq!(ds::raster_registers(&r, false, false), Ok(()));
}

/// Row 22, PA_CL_CLIP_CNTL.DX_LINEAR_ATTR_CLIP_ENA (bit 24): RADV writes 1 (`radv_emit_clipping`); the game writes 0 at every draw, and no draw of
/// the saves has a linear input (SPI_PS_INPUT_ENA bits 4..6 of its seven values 0x2, 0x302, 0x402, 0x802, 0xB02, 0x1002, 0x1302 are clear). The bit
/// is read only where a linear barycentric input exists: 0 there is `raster_state:PA_CL_CLIP_CNTL.DX_LINEAR_ATTR_CLIP_ENA`, 1 passes, and with no
/// linear input either value passes.
#[test]
fn covpa_linear_clip_rule_reads_only_linear_inputs() {
    let f = field("ctx-0528");
    assert_eq!((f.addr, f.lo, f.bits, f.kind, f.when), (0x28810, 24, 1, Kind::Is(1), Need::LinearInputs));
    for spi in [0x2, 0x302, 0x402, 0x802, 0xB02, 0x1002, 0x1302, 0] {
        assert!(!pastate::linear_inputs(spi), "the game's SPI_PS_INPUT_ENA {spi:#x}");
    }
    for bit in 4..7 {
        assert!(pastate::linear_inputs(0x2 | 1 << bit), "bit {bit}");
    }
    for clip_bit in [0, 1] {
        for spi in 0..0x80u32 {
            let mut r = baseline();
            put(&mut r, f, clip_bit);
            set(&mut r, pastate::SPI_PS_INPUT_ENA, spi);
            let linear = spi & 0x70 != 0;
            let want = if linear && clip_bit == 0 { Err("raster_state:PA_CL_CLIP_CNTL.DX_LINEAR_ATTR_CLIP_ENA") } else { Ok(()) };
            assert_eq!(ds::raster_registers(&r, false, false), want, "clip bit {clip_bit} spi {spi:#x}");
        }
    }
    // Must change nothing: the game's clip words 0x00080000 and 0x04080000 with its pixel inputs pass.
    for clip in [0x0008_0000u32, 0x0408_0000] {
        for spi in [0x2, 0x302, 0x1302] {
            let mut r = baseline();
            set(&mut r, 0x28810, clip);
            set(&mut r, pastate::SPI_PS_INPUT_ENA, spi);
            let got = ds::raster_registers(&r, false, false);
            assert_eq!(got, Ok(()), "clip {clip:#x} spi {spi:#x}");
        }
    }
}

/// Row 20, PA_CL_CLIP_CNTL.BOUNDARY_EDGE_FLAG_ENA (bit 18): the edge flag marks the edges the line and point polygon modes draw (the same reading and
/// source as USE_VTX_EDGE_FLAG, `vs_out_outputs`): inert where the polygon mode is fill, refused by name (`boundary_edge_flag`) in the other two.
#[test]
fn covpa_boundary_edge_flag_fill_only() {
    let range = [0f32.to_bits(), 1f32.to_bits()];
    let base = 1 << 19;
    for (mode, fill) in [(vk::PolygonMode::FILL, true), (vk::PolygonMode::LINE, false), (vk::PolygonMode::POINT, false)] {
        for flag in [0, 1u32] {
            let clip = base | flag << 18;
            let got = ds::clip_volume(pastate::clip_word(clip, mode == vk::PolygonMode::FILL), 0, range[0], range[1], range);
            let want = if flag == 1 && !fill { Err(ds::refusal::CLIP_EDGE_FLAG) } else { Ok((false, true, false)) };
            assert_eq!(got, want, "{mode:?} flag {flag}");
        }
    }
    // Must change nothing: every other bit of the word is untouched, and the game's words pass both ways.
    for clip in [0x0008_0000u32, 0x0408_0000, 0x0C08_0000, 0xFFFF_FFFF] {
        assert_eq!(pastate::clip_word(clip, true), clip & !(1 << 18));
        assert_eq!(pastate::clip_word(clip, false), clip);
    }
    for clip in [0x0008_0000u32, 0x0408_0000] {
        assert_eq!(pastate::clip_word(clip, true), clip);
        assert!(ds::clip_volume(clip, 0, range[0], range[1], range).is_ok());
    }
}

/// The verdict a form gives a pixel inside exactly the rectangles of `i` (bit n: inside rectangle n).
fn verdict(form: pastate::ClipForm, i: u32) -> bool {
    use pastate::ClipForm as F;
    match form {
        F::PassAll => true,
        F::PassNone => false,
        F::InsideAll(s) => i & u32::from(s) == u32::from(s),
        F::InsideAny(s) => i & u32::from(s) != 0,
        F::InsideNone(s) => i & u32::from(s) == 0,
    }
}

fn rects(r: &mut Regs, list: &[(u32, u32, u32, u32)]) {
    for (n, &(x0, y0, x1, y1)) in list.iter().enumerate() {
        set(r, 0x28210 + 8 * n as u32, x0 | y0 << 16);
        set(r, 0x28214 + 8 * n as u32, x1 | y1 << 16);
    }
}

/// Row 2, PA_SC_CLIPRECT_RULE.CLIP_RULE: bit i of the rule is the verdict for a pixel inside the set i of the four clip rectangles. Every one of the 65,536
/// rules is a form whose verdicts are exactly the rule's bits (so nothing is ever approximated), or is no rectangle test and is `cliprect_rule_unmodeled`.
/// Pass-all (0xFFFF, the game's word at every draw) reads no rectangle.
#[test]
fn covpa_every_clip_rule_is_exact_or_named() {
    let mut forms = 0;
    for rule in 0..=0xFFFFu32 {
        match pastate::cliprect_form(rule) {
            Some(form) => {
                forms += 1;
                for i in 0..16 {
                    assert_eq!(verdict(form, i), rule >> i & 1 != 0, "rule {rule:#x} set {i}");
                }
            }
            None => assert_eq!(pastate::unmodeled_rule(rule), rule),
        }
        if pastate::cliprect_form(rule).is_some() {
            assert_eq!(pastate::unmodeled_rule(rule), 0xFFFF);
        }
    }
    // Pass-all, pass-none, and the three tests over the fifteen non-empty sets of the four rectangles (single-rectangle sets coincide): 2 + 15 + 11 + 15.
    assert_eq!(forms, 2 + 15 + 11 + 15);
    // The refusals keep their name; the game's word is the same state as before.
    let mut r = baseline();
    // (0xFFFE is a form: inside any of the four. 0x0006, a pixel inside exactly one of the first two rectangles, is no test of Vulkan's.)
    set(&mut r, 0x2820C, 0x0006);
    assert_eq!(pastate::cliprect(&r), Err(ds::refusal::CLIPRECT_RULE));
    assert_eq!(ds::assembly(0, 0, 0, 0, pastate::unmodeled_rule(0x0006), false), Err(ds::refusal::CLIPRECT_RULE));
    set(&mut r, 0x2820C, 0xFFFF);
    assert_eq!(pastate::cliprect(&r), Ok(pastate::ClipRects::default()));
}

/// Row 2 continued: the Vulkan form of each test. Inside all of a set: the scissor intersected with the set's rectangles (exact, nothing from the device);
/// inside any / inside none: the set's rectangles as inclusive / exclusive discard rectangles in order (RADV `radv_emit_clip_rects_state`); pass-none: the
/// empty scissor.
#[test]
fn covpa_clip_rectangles_become_a_scissor_or_discard_rectangles() {
    let mut r = baseline();
    rects(&mut r, &[(10, 20, 110, 220), (50, 60, 150, 160), (0, 0, 0, 0), (7, 7, 9, 9)]);
    // Inside both of 0 and 1: the intersection.
    set(&mut r, 0x2820C, pastate::truth_for_test(0, 0b11));
    assert_eq!(pastate::cliprect(&r).unwrap().scissor, Some([50, 60, 110, 160]));
    // Pass-none: an empty scissor.
    set(&mut r, 0x2820C, 0);
    assert_eq!(pastate::cliprect(&r).unwrap().scissor, Some([0, 0, 0, 0]));
    // Inside any of 0, 1 and 3: three inclusive rectangles; none of 0 and 1: two exclusive ones.
    set(&mut r, 0x2820C, pastate::truth_for_test(1, 0b1011));
    let d = pastate::cliprect(&r).unwrap().discard.unwrap();
    assert!(!d.exclusive && d.count == 3);
    assert_eq!(d.rects[0], vk::Rect2D { offset: vk::Offset2D { x: 10, y: 20 }, extent: vk::Extent2D { width: 100, height: 200 } });
    assert_eq!(d.rects[2], vk::Rect2D { offset: vk::Offset2D { x: 7, y: 7 }, extent: vk::Extent2D { width: 2, height: 2 } });
    set(&mut r, 0x2820C, pastate::truth_for_test(2, 0b0101));
    let d = pastate::cliprect(&r).unwrap().discard.unwrap();
    // (Rectangle 2 is 0,0 to 0,0: empty, the far edge is not past the near edge.)
    assert!(d.exclusive && d.count == 2 && d.rects[1] == vk::Rect2D::default());
    // A window offset with a rectangle test is its named refusal; with pass-all it is read by no rule here.
    set(&mut r, 0x28200, 1);
    assert_eq!(pastate::cliprect(&r), Err("cliprect_with_window_offset"));
    set(&mut r, 0x2820C, 0xFFFF);
    assert_eq!(pastate::cliprect(&r), Ok(pastate::ClipRects::default()));
    // A rectangle register never written is a named refusal, not the zero it holds.
    let mut u = Regs::unwritten();
    u.set(Space::Ctx, (0x2820C - 0x28000) / 4, pastate::truth_for_test(0, 0b1));
    assert_eq!(pastate::cliprect(&u), Err("register_unwritten:PA_SC_CLIPRECT_0_TL"));
    // The scissor intersection of a scissor.
    let s = vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: 100, height: 100 } };
    assert_eq!(pastate::clip_scissor(s, None), s);
    assert_eq!(pastate::clip_scissor(s, Some([50, 60, 110, 160])), vk::Rect2D { offset: vk::Offset2D { x: 50, y: 60 }, extent: vk::Extent2D { width: 50, height: 40 } });
    assert_eq!(pastate::clip_scissor(s, Some([200, 0, 300, 100])).extent.width, 0);
}

/// Row 77, PA_SC_MODE_CNTL_0.LINE_STIPPLE_ENABLE and the stipple registers: RADV writes the Vulkan stipple as ENABLE = 1, PA_SC_LINE_STIPPLE = pattern |
/// (factor - 1) << 16 | AUTO_RESET_CNTL << 29 (1 for a line list, 2 for a strip, `radv_emit_raster_state`). Those two cases are the Vulkan stipple; every other
/// word with the enable set is named; with the enable clear (the game's word 2) nothing is read.
#[test]
fn covpa_line_stipple_is_vulkans_or_named() {
    use vk::PrimitiveTopology as T;
    let mut r = baseline();
    set(&mut r, 0x28A48, 2);
    for t in [T::LINE_LIST, T::LINE_STRIP, T::TRIANGLE_LIST] {
        for p in [vk::PolygonMode::FILL, vk::PolygonMode::LINE] {
            assert_eq!(pastate::line_stipple(&r, t, p), Ok(None), "off {t:?} {p:?}");
        }
    }
    set(&mut r, 0x28A48, 2 | 4);
    for (t, reset) in [(T::LINE_LIST, 1u32), (T::LINE_STRIP, 2)] {
        for (pattern, repeat) in [(0xAAAAu32, 0u32), (0x00FF, 3), (0x1234, 255)] {
            set(&mut r, 0x28A0C, pattern | repeat << 16 | reset << 29);
            let s = pastate::line_stipple(&r, t, vk::PolygonMode::FILL).unwrap().unwrap();
            assert_eq!((s.factor, u32::from(s.pattern)), (repeat + 1, pattern));
            // The other reset modes, the other bit order and a reserved bit are named.
            for bad in [0u32, 1, 2, 3].into_iter().filter(|&b| b != reset) {
                set(&mut r, 0x28A0C, pattern | repeat << 16 | bad << 29);
                assert_eq!(pastate::line_stipple(&r, t, vk::PolygonMode::FILL), Err("line_stipple_unsourced"));
            }
            for bit in [24, 25, 26, 27, 28, 31] {
                set(&mut r, 0x28A0C, pattern | repeat << 16 | reset << 29 | 1 << bit);
                assert_eq!(pastate::line_stipple(&r, t, vk::PolygonMode::FILL), Err("line_stipple_unsourced"), "bit {bit}");
            }
            set(&mut r, 0x28A0C, pattern | repeat << 16 | reset << 29);
            // The texture-coordinate registers RADV never writes.
            set(&mut r, 0x28824, 1);
            assert_eq!(pastate::line_stipple(&r, t, vk::PolygonMode::FILL), Err("line_stipple_unsourced"));
            set(&mut r, 0x28824, 0);
            set(&mut r, 0x28828, 1);
            assert_eq!(pastate::line_stipple(&r, t, vk::PolygonMode::FILL), Err("line_stipple_unsourced"));
            set(&mut r, 0x28828, 0);
        }
    }
    // A strip's reset mode on a list is named; a triangle with the enable set rasterizes no line and reads nothing.
    set(&mut r, 0x28A0C, 2 << 29);
    assert_eq!(pastate::line_stipple(&r, T::LINE_LIST, vk::PolygonMode::FILL), Err("line_stipple_unsourced"));
    assert_eq!(pastate::line_stipple(&r, T::TRIANGLE_LIST, vk::PolygonMode::FILL), Ok(None));
    assert_eq!(pastate::line_stipple(&r, T::TRIANGLE_LIST, vk::PolygonMode::LINE), Err("line_stipple_unsourced"));
    // Never written is named.
    let mut u = Regs::unwritten();
    u.set(Space::Ctx, (0x28A48 - 0x28000) / 4, 4);
    assert_eq!(pastate::line_stipple(&u, T::LINE_LIST, vk::PolygonMode::FILL), Err("register_unwritten:PA_SC_LINE_STIPPLE"));
}

/// Rows 102..108, PA_SC_CONSERVATIVE_RASTERIZATION_CNTL: exactly the two words RADV writes for Vulkan's overestimate and underestimate modes (with the
/// DB_EQAA and PA_SC_AA_CONFIG fields it writes with them) are those modes; the off form (the game's 0x6000) is off; any other word with an enable or an
/// override set is named.
#[test]
fn covpa_conservative_rasterization_is_vulkans_or_named() {
    use pastate::{OVER_WORD, UNDER_WORD};
    let mut r = baseline();
    let off = |r: &mut Regs, w: u32| {
        set(r, 0x28C4C, w);
        pastate::conservative(r)
    };
    // The off forms: the game's word, the console's clear word 0, and the same words with the unread fields anything.
    for w in [0x6000, 0, 0x4000, 1 << 12 | 0x6000, 0x3 << 25] {
        assert_eq!(off(&mut r, w), Ok(pastate::Conservative::Off), "{w:#x}");
    }
    for w in [1 << 21, 1 << 22, 1 << 23, 1 << 24] {
        assert_eq!(off(&mut r, w), Err("conservative_word_unsourced"), "{w:#x}");
    }
    // The on forms need the companion words.
    set(&mut r, 0x28804, 4 << 24);
    set(&mut r, 0x28BE0, 1 << 4);
    assert_eq!(off(&mut r, OVER_WORD), Ok(pastate::Conservative::Over));
    assert_eq!(off(&mut r, UNDER_WORD), Ok(pastate::Conservative::Under));
    assert_eq!(off(&mut r, OVER_WORD | 0x6000), Ok(pastate::Conservative::Over));
    for bit in (0..=28).filter(|b| ![13, 14].contains(b)) {
        for base in [OVER_WORD, UNDER_WORD] {
            let w = base ^ (1 << bit);
            // (Any single changed bit is a different word: named, except where the changed word is the other mode's or the off form's.)
            let got = off(&mut r, w);
            assert!(matches!(got, Err("conservative_word_unsourced") | Ok(pastate::Conservative::Off)), "{w:#x} {got:?}");
        }
    }
    set(&mut r, 0x28804, 3 << 24);
    assert_eq!(off(&mut r, OVER_WORD), Err("conservative_word_unsourced"));
    set(&mut r, 0x28804, 4 << 24);
    set(&mut r, 0x28BE0, 0);
    assert_eq!(off(&mut r, UNDER_WORD), Err("conservative_word_unsourced"));
    // Every other word with an enable set is named.
    set(&mut r, 0x28BE0, 1 << 4);
    for w in (0..(1u32 << 12)).step_by(7) {
        if w & 0x21 != 0 && w & !(1 << 13 | 1 << 14) != OVER_WORD && w & !(1 << 13 | 1 << 14) != UNDER_WORD {
            assert_eq!(off(&mut r, w), Err("conservative_word_unsourced"), "{w:#x}");
        }
    }
}

/// The three states together (`decide`): the game's words give the state of before (no discard rectangle, no stipple, conservative off, no scissor).
#[test]
fn covpa_the_games_words_change_nothing() {
    let mut r = baseline();
    for (a, v) in [(0x2820C, 0xFFFF), (0x28A48, 2), (0x28C4C, 0x6000), (0x28A44, 0x1002_0040)] {
        set(&mut r, a, v);
    }
    for t in [vk::PrimitiveTopology::TRIANGLE_LIST, vk::PrimitiveTopology::LINE_LIST, vk::PrimitiveTopology::POINT_LIST] {
        let d = pastate::decide(&r, t, vk::PolygonMode::FILL).unwrap();
        assert_eq!(d.emit, crate::gpu::native_pass::direct::part::PaEmit::default());
        assert_eq!(d.scissor, None);
    }
    // And the linear-attribute rule of row 22 and the edge flag rule of row 20 keep their words.
    assert!(!pastate::linear_inputs(0x1302));
}
