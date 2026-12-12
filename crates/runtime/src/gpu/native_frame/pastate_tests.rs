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
    for w in [1 << 22, 1 << 23, 1 << 24] {
        assert_eq!(off(&mut r, w), Err("conservative_word_unsourced"), "{w:#x}");
    }
    assert_eq!(off(&mut r, 1 << 21), Ok(pastate::Conservative::Off));
    // The on forms need the companion words.
    set(&mut r, 0x28804, 4 << 24);
    set(&mut r, 0x28BE0, 1 << 4);
    assert_eq!(off(&mut r, OVER_WORD), Ok(pastate::Conservative::Over));
    assert_eq!(off(&mut r, UNDER_WORD), Ok(pastate::Conservative::Under));
    assert_eq!(off(&mut r, OVER_WORD | 0x6000), Ok(pastate::Conservative::Over));
    for bit in (0..=28).filter(|b| ![13, 14, 21].contains(b)) {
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
        let d = pastate::decide(&r, t, vk::PolygonMode::FILL, true).unwrap();
        assert_eq!(d.emit, crate::gpu::native_pass::direct::part::PaEmit::default());
        assert_eq!(d.scissor, None);
    }
    // And the linear-attribute rule of row 22 and the edge flag rule of row 20 keep their words.
    assert!(!pastate::linear_inputs(0x1302));
}

// ---------------------------------------------------------------------------------------------
// covpa2r: the rasterizer second pass (vertex output flags, stereo, sample and mode controls, AA masks, binner)
// ---------------------------------------------------------------------------------------------

/// Every field the pass takes as free or gated holds any value of its bits and `raster_registers` still passes, with every topology kind (a one-sample and a
/// multisampled draw): rows ctx-0541 0545 0546 0547 (PA_SU_SC_MODE_CNTL), ctx-0584 (GS cut flag, gated), ctx-0634..0638 (PA_STEREO_CNTL, gated),
/// ctx-0698 (MSAA_ENABLE, gated), ctx-0713..0718, ctx-0720..0723 (PA_SC_MODE_CNTL_1), ctx-0968 (BIN_MAPPING_MODE), ctx-0984 and 0985 (conservative).
#[test]
fn covpa2r_free_fields_take_every_value() {
    let rows = [
        ("ctx-0541", Kind::Free), ("ctx-0545", Kind::Free), ("ctx-0546", Kind::Free), ("ctx-0547", Kind::Free), ("ctx-0584", Kind::Gated),
        ("ctx-0634", Kind::Gated), ("ctx-0635", Kind::Gated), ("ctx-0636", Kind::Gated), ("ctx-0637", Kind::Gated), ("ctx-0638", Kind::Gated),
        ("ctx-0698", Kind::Gated), ("ctx-0713", Kind::Free), ("ctx-0714", Kind::Free), ("ctx-0715", Kind::Free), ("ctx-0716", Kind::Free),
        ("ctx-0717", Kind::Free), ("ctx-0718", Kind::Free), ("ctx-0720", Kind::Free), ("ctx-0721", Kind::Free), ("ctx-0722", Kind::Free),
        ("ctx-0723", Kind::Free), ("ctx-0968", Kind::Free), ("ctx-0984", Kind::Free), ("ctx-0985", Kind::Free),
    ];
    for (row, kind) in rows {
        let f = field(row);
        assert_eq!(f.kind, kind, "{row}");
        for v in 0..(1u32 << f.bits) {
            let mut r = baseline();
            put(&mut r, f, v);
            for (lines, points, msaa) in [(false, false, false), (true, true, false), (false, false, true)] {
                assert_eq!(ds::raster_registers_ms(&r, lines, points, msaa), Ok(()), "{} = {v:#x}", f.name);
            }
        }
    }
    // The two conservative fields are read by `pastate::conservative`: NULL_SQUAD_AA_MASK_ENABLE takes both values in the off form, COVERAGE_AA_MASK_ENABLE
    // (AMD's PAL writes it) is a form of its own (`covpa2r2_coverage_aa_mask_enable`), not a conservative word.
    for (word, want) in [(0x6000u32, Ok(pastate::Conservative::Off)), (0x6000 | 1 << 20, Ok(pastate::Conservative::Off)), (0x6000 | 1 << 21, Ok(pastate::Conservative::Off))] {
        let mut r = baseline();
        set(&mut r, 0x28C4C, word);
        assert_eq!(pastate::conservative(&r), want, "{word:#x}");
    }
    // Must change nothing: a field of the table that is still checked is refused as before.
    let mut r = baseline();
    put(&mut r, field("ctx-0640"), 1);
    assert!(ds::raster_registers(&r, false, false).is_err());
}

/// The words of the saves (section 0 of the plan: every owned field 0) change nothing: `decide` takes them for every topology, with and without a depth plane,
/// and the census names nothing.
#[test]
fn covpa2r_saved_words_change_nothing() {
    let mut r = baseline();
    for (a, v) in [
        (0x28814, 0x0100_1A48), (0x2881C, 0x0124_0000), (0x28840, 0x0400_0000), (0x28A48, 2), (0x28A4C, 0x0602_0000), (0x28C38, !0), (0x28C3C, !0),
        (0x28C44, 0x01FD_2002), (0x28C4C, 0x6000), (0x2880C, 0x0002_0600),
    ] {
        set(&mut r, a, v);
    }
    for t in [vk::PrimitiveTopology::TRIANGLE_LIST, vk::PrimitiveTopology::LINE_LIST, vk::PrimitiveTopology::POINT_LIST, vk::PrimitiveTopology::TRIANGLE_STRIP] {
        for depth in [false, true] {
            let d = pastate::decide(&r, t, vk::PolygonMode::FILL, depth).unwrap();
            assert_eq!(d.emit, crate::gpu::native_pass::direct::part::PaEmit::default());
        }
    }
    for samples in [1, 4] {
        let mut named = Vec::new();
        pastate::census_rows(&r, samples, |n| named.push(n));
        assert!(named.is_empty(), "{named:?}");
    }
    assert_eq!(ds::raster_registers(&r, true, true), Ok(()));
    assert_eq!(ds::sample_mask_of(!0, !0, 1), ds::sample_mask(!0, !0));
}

/// POLY_OFFSET_PARA_ENABLE (row COVPA-0028): 0 and 1 x every primitive kind x polygon mode x depth plane x offset words (none, scale, offset, differing
/// front and back, clamp alone) x the unit word (fixed, float, reserved bits). A line or point draw with the bit, a depth plane and a nonzero pair gets the
/// offset as `LineBias` (the form's), from the front pair even where the back pair differs (a faceless primitive is front facing); every other draw gets none
/// (must change nothing); reserved unit bits are named.
#[test]
fn covpa2r2_para_bias() {
    use vk::PrimitiveTopology as T;
    let fmts = [(0xE8u32, -24i8, false), (0x1E9, -23, true), (0xF0, -16, false)];
    for para in [0u32, 1] {
        for t in [T::TRIANGLE_LIST, T::TRIANGLE_STRIP, T::TRIANGLE_FAN, T::POINT_LIST, T::LINE_LIST, T::LINE_STRIP, T::LINE_LIST_WITH_ADJACENCY, T::LINE_STRIP_WITH_ADJACENCY] {
            for polygon in [vk::PolygonMode::FILL, vk::PolygonMode::LINE, vk::PolygonMode::POINT] {
                for depth in [false, true] {
                    for (fmt, neg, float_fmt) in fmts {
                        // (front scale, front offset, back scale, back offset, clamp)
                        for words in [(0u32, 0u32, 0u32, 0u32, 0u32), (32f32.to_bits(), 0, 32f32.to_bits(), 0, 0), (0, 2f32.to_bits(), 0, 2f32.to_bits(), 0),
                            (32f32.to_bits(), 3f32.to_bits(), 32f32.to_bits(), 3f32.to_bits(), 0.5f32.to_bits()), (32f32.to_bits(), 0, 0, 0, 0), (0, 0, 0, 0, 1f32.to_bits()),
                            (0, 0, 32f32.to_bits(), 3f32.to_bits(), 0), (32f32.to_bits(), 3f32.to_bits(), 64f32.to_bits(), 7f32.to_bits(), 0)] {
                            let mut r = baseline();
                            set(&mut r, 0x28814, para << 13);
                            for (a, w) in [0x28B80u32, 0x28B84, 0x28B88, 0x28B8C, 0x28B7C].into_iter().zip([words.0, words.1, words.2, words.3, words.4]) {
                                set(&mut r, a, w);
                            }
                            set(&mut r, 0x28B78, fmt);
                            let line_or_point = !matches!(t, T::TRIANGLE_LIST | T::TRIANGLE_STRIP | T::TRIANGLE_FAN);
                            // A line or point takes the front pair (a faceless primitive is front facing): the back pair alone is no offset.
                            let nonzero = words.0 != 0 || words.1 != 0;
                            let got = pastate::para_bias(&r, t, depth);
                            let ctx = format!("para {para} {t:?} {polygon:?} depth {depth} fmt {fmt:#x} words {words:?}");
                            if para == 1 && depth && line_or_point && nonzero {
                                let b = got.unwrap().unwrap_or_else(|| panic!("{ctx}"));
                                assert_eq!((b.offset, b.scale, b.clamp, b.neg, b.float_fmt), (words.1, (f32::from_bits(words.0) / 16.0).to_bits(), words.4, neg, float_fmt), "{ctx}");
                            } else {
                                assert_eq!(got, Ok(None), "{ctx}");
                            }
                            // `decide` carries the same offset (and no refusal for a state that has one).
                            let d = pastate::decide(&r, t, polygon, depth);
                            assert_eq!(d.map(|d| d.bias).unwrap(), got.unwrap(), "{ctx}");
                        }
                    }
                }
            }
        }
    }
    // Reserved bits of the unit word are named.
    let mut r = baseline();
    set(&mut r, 0x28814, 1 << 13);
    set(&mut r, 0x28B84, 1f32.to_bits());
    set(&mut r, 0x28B8C, 1f32.to_bits());
    set(&mut r, 0x28B78, 1 << 9);
    assert_eq!(pastate::para_bias(&r, vk::PrimitiveTopology::LINE_LIST, true), Err(ds::refusal::DEPTH_BIAS_FORMAT));
}

/// What a draw with no pixel stage needs (`draw::ps_out_need_no_pixel`, the generated minimal pixel stage of `forms`): per-pixel AA masks as a `SampleMask`
/// output (row COVPA-0096 to 0098), the line and point depth offset as a `FragDepth` output (row COVPA-0028), both, or nothing (the draw keeps the game's
/// pair with no pixel stage and no form). Every sample count, every primitive kind, with and without a depth plane, and the front and back words that differ.
#[test]
fn covpa2r3_a_draw_with_no_pixel_stage_gets_the_forms_outputs() {
    use vk::PrimitiveTopology as T;
    let need = super::draw::ps_out_need_no_pixel;
    // Must change nothing: the console's words (all-ones masks, no offset enable) need no form, for every topology, sample count and depth plane.
    for t in [T::TRIANGLE_LIST, T::LINE_LIST, T::POINT_LIST, T::LINE_STRIP] {
        for samples in [1u32, 2, 4, 8] {
            for depth in [false, true] {
                assert!(need(&baseline(), samples, t, depth).unwrap().is_default(), "{t:?} {samples} {depth}");
            }
        }
    }
    // Masks that differ between the pixels of a quad (in a bit of the draw's samples): the output form with the four masks; a differing bit past the samples: none.
    for samples in [2u32, 4] {
        let mut r = baseline();
        set(&mut r, 0x28C38, 0x0003_0001);
        set(&mut r, 0x28C3C, 0x0001_0003);
        let out = need(&r, samples, T::TRIANGLE_LIST, true).unwrap();
        let a = out.aa.unwrap_or_else(|| panic!("{samples} samples: the masks differ"));
        assert!(a.out && !a.cover && out.bias.is_none());
        let keep = (1u32 << samples) - 1;
        assert_eq!(a.masks, [1 & keep, 3 & keep, 3 & keep, 1 & keep].map(|m| m as u16));
    }
    let mut r = baseline();
    set(&mut r, 0x28C38, 0x00F0_00F0);
    set(&mut r, 0x28C3C, 0x0000_00F0);
    assert!(need(&r, 1, T::TRIANGLE_LIST, true).unwrap().is_default(), "the masks differ only in bits past the one sample");
    // The offset of a line or point draw with a depth plane: from the front pair, also where the back pair differs; none for a triangle draw or no depth plane.
    let mut r = baseline();
    set(&mut r, 0x28814, 1 << 13);
    for (a, w) in [(0x28B80u32, 32f32), (0x28B84, 3f32), (0x28B88, 64f32), (0x28B8C, 7f32)] {
        set(&mut r, a, w.to_bits());
    }
    set(&mut r, 0x28B78, 0xE8);
    for t in [T::POINT_LIST, T::LINE_LIST, T::LINE_STRIP, T::LINE_LIST_WITH_ADJACENCY] {
        let b = need(&r, 1, t, true).unwrap().bias.unwrap_or_else(|| panic!("{t:?}: the offset"));
        assert_eq!((b.offset, b.scale), (3f32.to_bits(), 2f32.to_bits()), "{t:?}: the front pair");
        assert!(need(&r, 1, t, false).unwrap().bias.is_none(), "{t:?}: no depth plane");
    }
    for t in [T::TRIANGLE_LIST, T::TRIANGLE_STRIP] {
        assert!(need(&r, 1, t, true).unwrap().is_default(), "{t:?}: polygons take Vulkan's bias");
    }
    // Both at once, and the named stop of a reserved unit word.
    set(&mut r, 0x28C38, 0x0003_0001);
    let out = need(&r, 4, T::LINE_LIST, true).unwrap();
    assert!(out.aa.is_some() && out.bias.is_some());
    set(&mut r, 0x28B78, 1 << 9);
    assert_eq!(need(&r, 4, T::LINE_LIST, true), Err(ds::refusal::DEPTH_BIAS_FORMAT));
}

/// The offset a program takes (`bias_for_program`): a program that exports depth has none; one ordered early against its stores is named; the rest take it.
#[test]
fn covpa2r2_para_bias_by_program() {
    let b = pastate::LineBias { offset: 1f32.to_bits(), scale: 0, clamp: 0, neg: -24, float_fmt: false };
    // DB_SHADER_CONTROL words: Z_ORDER bits 5:4 (0 LATE_Z, 1 EARLY_Z_THEN_LATE_Z, 2 RE_Z, 3 EARLY_Z_THEN_RE_Z), EXEC_ON_HIER_FAIL bit 9, DEPTH_BEFORE_SHADER bit 12.
    for early_and_late in [false, true] {
        assert_eq!(pastate::bias_for_program(None, 0x10, true, early_and_late), Ok(None));
        // Z_EXPORT_ENABLE: its own depth replaces the offset one (no form).
        for shader in [0x1u32, 0x11, 0x201, 0x1001] {
            assert_eq!(pastate::bias_for_program(Some(b), shader, true, early_and_late), Ok(None), "{shader:#x}");
        }
        // A program that writes no memory shows no order; the late orders take the form; the early ones are named.
        assert_eq!(pastate::bias_for_program(Some(b), 0x10, false, early_and_late), Ok(Some(b)));
        assert_eq!(pastate::bias_for_program(Some(b), 0x1010, false, early_and_late), Ok(Some(b)));
        for late in [0x0u32, 0x20, 0x200, 0x210] {
            assert_eq!(pastate::bias_for_program(Some(b), late, true, early_and_late), Ok(Some(b)), "{late:#x}");
        }
        for early in [0x10u32, 0x30, 0x1000, 0x1200] {
            let want = if early & 0x200 != 0 && early & 0x1000 == 0 { Ok(Some(b)) } else { Err(pastate::refusal::DEPTH_BIAS_EARLY_TESTS) };
            assert_eq!(pastate::bias_for_program(Some(b), early, true, early_and_late), want, "{early:#x} {early_and_late}");
        }
    }
    // A stencil export with early tests and no device offer falls back to the late order, which takes the form.
    assert_eq!(pastate::bias_for_program(Some(b), 0x12, true, false), Ok(Some(b)));
}

/// KILL_PIX_POST_HI_Z (row COVPA-0081) x DB_SHADER_CONTROL.EXEC_ON_HIER_FAIL, and BIN_MAPPING_MODE (row ctx-0968): both bits are scheduling; the pair of bits is the
/// late order of the tests (`targets::ps_order`), with the program run for every fragment; 3 of the mapping mode is named.
#[test]
fn covpa2r2_kill_pix_post_hiz_is_the_late_order_and_binner_mapping() {
    for hiz in [0u32, 1 << 14] {
        for shader in [0u32, 0x10, 0x50, 0x810, 0x1410, 0x20600, 0x200, 0x400, 0x210, 0x1200] {
            let mut r = baseline();
            set(&mut r, 0x28A4C, 0x0602_0000 | hiz);
            set(&mut r, 0x2880C, shader);
            assert_eq!(pastate::scheduling(&r), Ok(()), "hiz {hiz:#x} shader {shader:#x}");
            let d = pastate::decide(&r, vk::PrimitiveTopology::TRIANGLE_LIST, vk::PolygonMode::FILL, true).map(|_| ());
            assert_eq!(d, Ok(()));
            // EXEC_ON_HIER_FAIL set and no DEPTH_BEFORE_SHADER: the program that writes memory runs for every fragment and the tests follow it.
            if shader & 0x200 != 0 && shader & 0x1000 == 0 {
                for early_and_late in [false, true] {
                    assert_eq!(super::targets::ps_order(shader, true, early_and_late), super::targets::PsOrder::Late, "{shader:#x}");
                }
            }
            // A program that writes no memory shows no order whatever the bits are.
            assert_eq!(super::targets::ps_order(shader, false, true), super::targets::PsOrder::Unseen);
        }
    }
    for mode in 0..4u32 {
        let mut r = baseline();
        set(&mut r, 0x28C44, 0x01FD_2002 | mode << 29);
        let want = if mode == 3 { Err(pastate::refusal::BINNER_MAPPING_UNDEFINED) } else { Ok(()) };
        assert_eq!(pastate::scheduling(&r), want, "mode {mode}");
        assert_eq!(ds::raster_registers(&r, true, true), Ok(()), "mode {mode} is not the table's");
    }
}

/// The census names each inert field once where it holds a value other than the console's clear state, and PS_ITER_SAMPLE only for one sample.
#[test]
fn covpa2r_census_rows() {
    let names = |r: &Regs, samples| {
        let mut v = Vec::new();
        pastate::census_rows(r, samples, |n| v.push(n));
        v
    };
    for (a, bit, name) in [
        (0x28814u32, 13u32, "pa_inert:POLY_OFFSET_PARA_ENABLE"), (0x28814, 21, "pa_inert:MULTI_PRIM_IB_ENA"), (0x28814, 22, "pa_inert:RIGHT_TRIANGLE_ALTERNATE_GRADIENT_REF"),
        (0x28814, 23, "pa_inert:NEW_QUAD_DECOMPOSITION"), (0x28A4C, 11, "pa_inert:ZMM_LINE_EXTENT"), (0x28A4C, 12, "pa_inert:ZMM_LINE_OFFSET"),
        (0x28A4C, 13, "pa_inert:ZMM_RECT_EXTENT"), (0x28A4C, 15, "pa_inert:KILL_PIX_POST_DETAIL_MASK"), (0x28A4C, 18, "pa_inert:MULTI_GPU_SUPERTILE_ENABLE"),
        (0x28A4C, 19, "pa_inert:GPU_ID_OVERRIDE_ENABLE"), (0x28A4C, 22, "pa_inert:GPU_ID_OVERRIDE"), (0x28A4C, 24, "pa_inert:MULTI_GPU_PRIM_DISCARD_ENABLE"),
        (0x28C44, 29, "pa_inert:BIN_MAPPING_MODE"), (0x28C44, 30, "pa_inert:BIN_MAPPING_MODE"), (0x28C4C, 20, "pa_inert:NULL_SQUAD_AA_MASK_ENABLE"),
        (0x2881C, 25, "pa_inert:USE_VTX_GS_CUT_FLAG"),
    ] {
        let mut r = baseline();
        set(&mut r, a, 1 << bit);
        assert_eq!(names(&r, 1), vec![name], "{a:#x} bit {bit}");
    }
    let mut r = baseline();
    set(&mut r, 0x28A4C, 1 << 16);
    assert_eq!(names(&r, 1), vec!["pa_inert:PS_ITER_SAMPLE"]);
    assert!(names(&r, 4).is_empty(), "a multisampled draw's PS_ITER_SAMPLE is msaa::decide's");
    assert!(names(&baseline(), 1).is_empty());
}

/// The AA masks of the four pixels (rows COVPA-0096..0098): only the bits of the draw's samples are compared by `sample_mask_of` (unchanged), and a draw whose
/// pixels differ in one of them gets the all-ones Vulkan mask and the form's per-pixel `SampleMask` output (`aa_masks`); the same masks give no form.
#[test]
fn covpa2r2_sample_mask_reads_the_samples_bits() {
    let m = 0x00FFu32;
    let same = (m | m << 16, m | m << 16);
    for samples in [1u32, 2, 4, 8, 16] {
        let keep = (1u32 << samples) - 1;
        for bit in 0..16u32 {
            for (w0, w1) in [(same.0 ^ (1 << (16 + bit)), same.1), (same.0, same.1 ^ (1 << bit)), (same.0, same.1 ^ (1 << (16 + bit)))] {
                let mut r = baseline();
                set(&mut r, 0x28C38, w0);
                set(&mut r, 0x28C3C, w1);
                let form = pastate::aa_masks(&r, samples, false);
                if keep & (1 << bit) != 0 {
                    assert_eq!(ds::sample_mask_of(w0, w1, samples), Err(ds::refusal::SAMPLE_MASK_PIXELS), "{samples} samples bit {bit}");
                    let f = form.unwrap_or_else(|| panic!("{samples} samples bit {bit}: a form"));
                    assert!(f.out && !f.cover, "{samples} samples bit {bit}");
                    // The form's masks are the pixels' in the register order X0Y0, X1Y0, X0Y1, X1Y1, with the bits of the samples only.
                    assert_eq!(f.masks, [w0 & keep, (w0 >> 16) & keep, w1 & keep, (w1 >> 16) & keep].map(|x| x as u16), "{samples} samples bit {bit}");
                    assert!(pastate::aa_masks_differ(&r, samples));
                    // The decode of the draw takes all ones for the Vulkan mask.
                    assert_eq!(ds::sample_mask_of(!0, !0, samples), Ok([!0, !0]));
                } else {
                    assert_eq!(ds::sample_mask_of(w0, w1, samples), Ok([m | 0xFFFF_0000, !0]), "{samples} samples bit {bit} selects no sample");
                    assert_eq!(form, None, "{samples} samples bit {bit} selects no sample: no form");
                }
            }
        }
    }
    // Must change nothing: the 16-sample form is `sample_mask`, and the console's all-ones words give the same mask words and no form.
    assert_eq!(ds::sample_mask_of(same.0, same.1, 16), ds::sample_mask(same.0, same.1));
    assert_eq!(ds::sample_mask_of(!0, !0, 1), Ok([!0, !0]));
    for samples in [1u32, 2, 4, 8, 16] {
        for (w0, w1) in [(!0u32, !0u32), (same.0, same.1), (0, 0)] {
            let mut r = baseline();
            set(&mut r, 0x28C38, w0);
            set(&mut r, 0x28C3C, w1);
            assert_eq!(pastate::aa_masks(&r, samples, true), None, "{samples} samples {w0:#x}: uniform masks, COVERAGE_AA_MASK_ENABLE clear");
        }
    }
}

/// COVERAGE_AA_MASK_ENABLE (row COVPA-0105, PA_SC_CONSERVATIVE_RASTERIZATION_CNTL bit 21; AMD's PAL writes it 1 for the overestimate mode and 0 for the
/// underestimate): it changes no conservative mode (the off word and RADV's two words with the bit either way are the same modes), and gives a program that reads
/// the covered-samples input the AA mask's coverage (`cover`), only where the masks are not all ones in the draw's sample bits.
#[test]
fn covpa2r2_coverage_aa_mask_enable() {
    use pastate::{OVER_WORD, UNDER_WORD};
    let mut r = baseline();
    set(&mut r, 0x28804, 4 << 24);
    set(&mut r, 0x28BE0, 1 << 4);
    for bit21 in [0u32, 1 << 21] {
        for (word, want) in [(0x6000u32, pastate::Conservative::Off), (OVER_WORD, pastate::Conservative::Over), (UNDER_WORD, pastate::Conservative::Under), (OVER_WORD | 0x6000, pastate::Conservative::Over)] {
            set(&mut r, 0x28C4C, word | bit21);
            assert_eq!(pastate::conservative(&r), Ok(want), "{word:#x} bit21 {bit21:#x}");
        }
    }
    // The other named bits still refuse: bit 21 is read apart from them.
    set(&mut r, 0x28C4C, 1 << 21 | 1 << 22);
    assert_eq!(pastate::conservative(&r), Err(pastate::refusal::CONSERVATIVE_WORD));
    for samples in [1u32, 2, 4, 8, 16] {
        let keep = (1u32 << samples) - 1;
        for (m0, m1, m2, m3) in [(keep, keep, keep, keep), (keep >> 1, keep >> 1, keep >> 1, keep >> 1), (0, 0, 0, 0), (keep, keep, keep & 1, keep)] {
            let mut r = baseline();
            set(&mut r, 0x28C38, m0 | m1 << 16);
            set(&mut r, 0x28C3C, m2 | m3 << 16);
            let uniform = m0 == m1 && m1 == m2 && m2 == m3;
            let full = [m0, m1, m2, m3].iter().all(|&m| m == keep);
            for bit21 in [0u32, 1 << 21] {
                set(&mut r, 0x28C4C, 0x6000 | bit21);
                for reads in [false, true] {
                    let got = pastate::aa_masks(&r, samples, reads);
                    let ctx = format!("{samples} samples masks {m0:#x} {m1:#x} {m2:#x} {m3:#x} bit21 {bit21:#x} reads {reads}");
                    let cover = bit21 != 0 && reads && !full;
                    if uniform && !cover {
                        assert_eq!(got, None, "{ctx}");
                    } else {
                        let f = got.unwrap_or_else(|| panic!("{ctx}"));
                        assert_eq!((f.out, f.cover), (!uniform, cover), "{ctx}");
                    }
                }
            }
        }
    }
}
