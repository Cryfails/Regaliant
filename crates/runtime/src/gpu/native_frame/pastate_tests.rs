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
/// is counted only where a linear barycentric input exists (`pastate::clip_notes`, covpa2v: the covpa refusal of 0 there is gone); the raster table reads
/// neither value (see `covpa2v_clip_bits_are_free_and_counted`).
#[test]
fn covpa_linear_clip_rule_reads_only_linear_inputs() {
    let f = field("ctx-0528");
    assert_eq!((f.addr, f.lo, f.bits, f.kind, f.when), (0x28810, 24, 1, Kind::Free, Need::LinearInputs));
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
            let _ = linear;
            assert_eq!(ds::raster_registers(&r, false, false), Ok(()), "clip bit {clip_bit} spi {spi:#x}");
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

// ---------------------------------------------------------------------------------------------
// The second pass (covpa2v)
// ---------------------------------------------------------------------------------------------

fn bits(v: [f32; 4]) -> [u32; 4] {
    v.map(f32::to_bits)
}

/// The transform words of viewport `n`: XSCALE, XOFFSET, YSCALE, YOFFSET, ZSCALE, ZOFFSET.
fn put_viewport(r: &mut Regs, n: u32, words: [f32; 6]) {
    for (k, w) in words.iter().enumerate() {
        set(r, 0x2843C + 0x18 * n + 4 * k as u32, w.to_bits());
    }
}

/// Rows 1, 3 and 4, PA_SC_WINDOW_SCISSOR_TL, PA_SC_GENERIC_SCISSOR_TL and PA_SC_VPORT_SCISSOR_n_TL .WINDOW_OFFSET_DISABLE (bit 31), and the window offset
/// itself (PA_SC_WINDOW_OFFSET, two signed 16-bit fields): a scissor whose bit is clear is moved by the offset, one whose bit is set is not, the screen
/// scissor never is. With a zero offset `window_scissor` is `scissor_of`.
#[test]
fn covpa2v_window_offset_moves_every_scissor_that_takes_it() {
    use crate::gpu::native_pass::direct::part::scissor_of;
    let area = (1920, 1080);
    let rect = |x0: u32, y0: u32, x1: u32, y1: u32| (x0 | y0 << 16, x1 | y1 << 16);
    let disable = 1u32 << 31;
    let screen = rect(0, 0, 1920, 1080);
    // Zero offset: the same as `scissor_of`, for every combination of the disable bits and the viewport scissor enable.
    for d in 0..8u32 {
        for vport in [false, true] {
            let mut rects = [screen, rect(10, 20, 500, 400), rect(30, 40, 900, 800), rect(50, 60, 700, 600)];
            for k in 0..3 {
                if d >> k & 1 != 0 {
                    rects[k + 1].0 |= disable;
                }
            }
            assert_eq!(pastate::window_scissor(rects, vport, area, (0, 0)), scissor_of(rects, vport, area), "disable {d} vport {vport}");
        }
    }
    // Each scissor alone, with the offset (3, 4): moved when its bit is clear and not when it is set; clipped to the area.
    let off = (3, 4);
    for (k, alone) in [(1usize, rect(10, 20, 500, 400)), (2, rect(10, 20, 500, 400)), (3, rect(10, 20, 500, 400))] {
        let mut rects = [screen, rect(0, 0, 0, 0), rect(0, 0, 0, 0), rect(0, 0, 0, 0)];
        rects[k] = alone;
        assert_eq!(pastate::window_scissor(rects, true, area, off), (13, 24, 503, 404), "scissor {k} takes the offset");
        rects[k].0 |= disable;
        assert_eq!(pastate::window_scissor(rects, true, area, off), (10, 20, 500, 400), "scissor {k} disables it");
    }
    // The screen scissor never takes it; the viewport scissor only with its enable.
    let rects = [rect(100, 100, 800, 700), rect(0, 0, 0, 0), rect(0, 0, 0, 0), rect(0, 0, 0, 0)];
    assert_eq!(pastate::window_scissor(rects, false, area, off), (100, 100, 800, 700));
    let rects = [screen, rect(0, 0, 0, 0), rect(0, 0, 0, 0), rect(10, 10, 20, 20)];
    assert_eq!(pastate::window_scissor(rects, false, area, off), (0, 0, 1920, 1080), "no viewport scissor without VPORT_SCISSOR_ENABLE");
    // A negative offset (the window left of and above the screen origin) and the clip to the area.
    let rects = [screen, rect(10, 20, 500, 400), rect(0, 0, 0, 0), rect(0, 0, 0, 0)];
    assert_eq!(pastate::window_scissor(rects, false, area, (-20, -30)), (0, 0, 480, 370));
    assert_eq!(pastate::window_scissor(rects, false, area, (1500, 700)), (1510, 720, 1920, 1080));
    // The register: X in bits 0..15, Y in bits 16..31, both signed.
    let mut r = Regs::new();
    assert_eq!(pastate::window_offset(&r), (0, 0));
    set(&mut r, 0x28200, 0x0004_0003);
    assert_eq!(pastate::window_offset(&r), (3, 4));
    set(&mut r, 0x28200, 0xFFFC_FFFD);
    assert_eq!(pastate::window_offset(&r), (-3, -4));
    // The vertices take the offset only with PA_SU_SC_MODE_CNTL.VTX_WINDOW_OFFSET_ENABLE (bit 16).
    assert_eq!(pastate::vertex_offset(&r), (0, 0));
    set(&mut r, 0x28814, 1 << 16);
    assert_eq!(pastate::vertex_offset(&r), (-3, -4));
    // The raster table: the draw path leaves the window offset to `pastate`; the sealed predicate with `Handled::NONE` still refuses (its fixtures).
    let mut r = baseline();
    set(&mut r, 0x28200, 0x0004_0003);
    for a in [0x28204, 0x28240] {
        set(&mut r, a, 0);
    }
    assert_eq!(ds::raster_registers_handled(&r, false, false, false, ds::Handled::PASS_TWO), Ok(()));
    assert_eq!(ds::raster_registers_handled(&r, false, false, false, ds::Handled::NONE), Err(ds::refusal::WINDOW_OFFSET));
    // The vertex window offset with an offset no longer refuses in `assembly` when the draw hands the predicate no offset.
    assert_eq!(ds::assembly(1 << 16, 0, 0, 0, 0xFFFF, false), Ok(()));
    assert_eq!(ds::assembly(1 << 16, 0x0004_0003, 0, 0, 0xFFFF, false), Err(ds::refusal::WINDOW_OFFSET));
}

/// Rows 33..38, PA_CL_VTE_CNTL VPORT_{X,Y,Z}_{SCALE,OFFSET}_ENA (bits 0..5): every one of the 64 combinations with the vertex formats clear is a Vulkan
/// viewport whose disabled scale is 1 and offset 0; the all-set word is bit for bit what `viewport` takes; a vertex format bit is not this rule's.
#[test]
fn covpa2v_every_transform_enable_combination_is_a_viewport() {
    let words = [2.0f32, 3.0, -4.0, 5.0, 0.5, 0.25].map(f32::to_bits);
    for vte in 0..64u32 {
        let (v2, w2) = pastate::vte_words(vte, words);
        assert_eq!(v2, 0x3F, "enables {vte:#x}");
        let pick = |k: usize, off: f32| if vte >> k & 1 != 0 { f32::from_bits(words[k]) } else { off };
        let (sx, ox, sy, oy, sz, oz) = (pick(0, 1.0), pick(1, 0.0), pick(2, 1.0), pick(3, 0.0), pick(4, 1.0), pick(5, 0.0));
        let want = [ox - sx, oy - sy, 2.0 * sx, 2.0 * sy, oz, oz + sz].map(f32::to_bits);
        assert_eq!(ds::viewport(v2, w2, true, false), Ok(want), "enables {vte:#x}");
        if vte == 0x3F {
            assert_eq!((v2, w2), (vte, words), "all six set: the words as they are");
        }
    }
    // The formats: the word and the words are returned as they are, and the sealed predicate refuses as before.
    for (vte, name) in [(0x13Fu32, ds::refusal::VIEWPORT_VERTEX_FORMAT), (0x23F, ds::refusal::VIEWPORT_VERTEX_FORMAT), (0x100, ds::refusal::VIEWPORT_TRANSFORM), (0x2A | 0x200, ds::refusal::VIEWPORT_TRANSFORM)] {
        assert_eq!(pastate::vte_words(vte, words), (vte, words), "{vte:#x}");
        assert_eq!(ds::viewport(vte, words, false, false), Err(name), "{vte:#x}");
    }
    // The W0 format (bit 10) is not read by the transform: the game's 0x43F is the all-set transform.
    assert_eq!(pastate::vte_words(0x43F, words), (0x43F, words));
}

/// Row 91, PA_SU_VTX_CNTL.PIX_CENTER (bit 0): 1 is Vulkan's pixel centre (no change); 0 is the D3D9 convention, the half pixel of the viewport of every one
/// of the sixteen viewports. The raster table reads neither value.
#[test]
fn covpa2v_pixel_centre_is_the_half_pixel() {
    let area = (1920, 1080);
    for pix in [0u32, 1] {
        let mut r = Regs::new();
        set(&mut r, 0x28818, 0x3F);
        set(&mut r, 0x28BE4, pix);
        for n in 0..16 {
            put_viewport(&mut r, n, [960.0, 960.0, -540.0, 540.0, 1.0, 0.0]);
            let g = pastate::geometry(&r, n, area, || false);
            assert_eq!(g.shift, if pix == 0 { (0.5, 0.5) } else { (0.0, 0.0) }, "viewport {n} pix {pix}");
            assert_eq!(g.discard, None);
            let v = ds::viewport(g.vte, g.words, false, false).unwrap();
            let moved = pastate::shifted(v, g.shift);
            let x = f32::from_bits(v[0]);
            assert_eq!(f32::from_bits(moved[0]), if pix == 0 { x + 0.5 } else { x });
            assert_eq!(moved[2..], v[2..], "the size and depth do not move");
            if pix == 1 {
                assert_eq!(moved, v, "no shift: the same bits");
            }
        }
        let mut t = baseline();
        set(&mut t, 0x28BE4, pix);
        assert_eq!(ds::raster_registers(&t, true, true), Ok(()), "pix {pix}");
    }
    // With the vertex window offset the half pixel and the offset add.
    let mut r = Regs::new();
    set(&mut r, 0x28818, 0x3F);
    set(&mut r, 0x28BE4, 0);
    set(&mut r, 0x28200, 0x0004_0003);
    assert_eq!(pastate::geometry(&r, 0, area, || false).shift, (0.5, 0.5), "no vertex offset without the mode bit");
    set(&mut r, 0x28814, 1 << 16);
    assert_eq!(pastate::geometry(&r, 0, area, || false).shift, (3.5, 4.5));
}

/// Rows 7..10, PA_CL_VPORT_{X,Y}{SCALE,OFFSET}: a non-finite word draws nothing, a zero scale draws nothing for plain fill triangles and stays the
/// named refusal for every other primitive; a negative scale is the mirror it was; every finite value is a viewport as before.
#[test]
fn covpa2v_degenerate_scales_draw_nothing_or_stay_named() {
    let area = (1920, 1080);
    let base = [960.0f32, 960.0, -540.0, 540.0, 1.0, 0.0];
    for (word, value, plain, want) in [
        (0usize, f32::NAN, false, Some(pastate::note::VIEWPORT_NOT_FINITE)),
        (1, f32::INFINITY, false, Some(pastate::note::VIEWPORT_NOT_FINITE)),
        (2, f32::NEG_INFINITY, true, Some(pastate::note::VIEWPORT_NOT_FINITE)),
        (3, f32::NAN, true, Some(pastate::note::VIEWPORT_NOT_FINITE)),
        (0, 0.0, true, Some(pastate::note::VIEWPORT_SCALE_ZERO)),
        (2, 0.0, true, Some(pastate::note::VIEWPORT_SCALE_ZERO)),
        (0, 0.0, false, None),
        (2, 0.0, false, None),
        (0, -960.0, false, None),
        (1, 0.0, false, None),
        (3, -7.5, true, None),
    ] {
        let mut w = base;
        w[word] = value;
        let mut r = Regs::new();
        // 0x43F: the six transform enables and VTX_W0_FMT (the 1/w convention), so a viewport the Vulkan viewport holds is not the vertex form's (`needs_transform`).
        set(&mut r, 0x28818, 0x43F);
        // DX_CLIP_SPACE_DEF: the 0 to 1 depth range the viewport predicate is handed (`ds::viewport(.., false)` below); the transform's own viewport is the render area with it.
        set(&mut r, 0x28810, 1 << 19);
        put_viewport(&mut r, 0, w);
        let g = pastate::geometry(&r, 0, area, || plain);
        assert_eq!(g.discard, want, "word {word} = {value} plain {plain}");
        let got = ds::viewport(g.vte, g.words, true, false);
        if want.is_some() {
            // The viewport is the render area: an ordinary viewport for every other rule.
            assert_eq!(got, Ok([0.0, 0.0, 1920.0, 1080.0, 0.0, 1.0].map(f32::to_bits)), "word {word} = {value}");
        } else if (value == 0.0 && (word == 0 || word == 2)) || (word == 0 && value < 0.0) {
            // covpa2v2: a zero scale of a primitive with a length is the vertex form's transform (the window coordinate is the same at every vertex), on the render area; so is a mirrored x.
            assert!(g.xform.is_some(), "word {word} = {value} not plain: the transform");
            assert_eq!(got, Ok([0.0, 0.0, 1920.0, 1080.0, 0.0, 1.0].map(f32::to_bits)), "word {word} = {value} not plain");
        } else {
            assert_eq!(got, ds::viewport(0x3F, w.map(f32::to_bits), true, false), "word {word} = {value}: the viewport as before");
            assert!(got.is_ok());
        }
    }
    // The plain triangle test: triangles in the fill polygon mode with no conservative word; lines, points, the line polygon mode and the overestimate are not.
    let mut r = baseline();
    set(&mut r, 0x28814, 0); // PA_SU_SC_MODE_CNTL: fill
    r.set(Space::Uc, 0x242, 4);
    assert!(pastate::plain_triangles(&r));
    for prim in [5, 6] {
        r.set(Space::Uc, 0x242, prim);
        assert!(pastate::plain_triangles(&r), "primitive {prim}");
    }
    for prim in [1, 2, 3, 7] {
        r.set(Space::Uc, 0x242, prim);
        assert!(!pastate::plain_triangles(&r), "primitive {prim}");
    }
    r.set(Space::Uc, 0x242, 4);
    set(&mut r, 0x28C4C, pastate::OVER_WORD);
    set(&mut r, 0x28804, 4 << 24);
    set(&mut r, 0x28BE0, 1 << 4);
    assert!(!pastate::plain_triangles(&r), "conservative overestimate");
}

/// Rows 5 and 6, PA_SC_VPORT_ZMIN_n and ZMAX_n: the clamp range ordered (a reversed pair), a NaN bound clamping nothing on its side, cut to [0, 1] on a
/// fixed-point attachment; an ordered pair of numbers on a float attachment is the same bits.
#[test]
fn covpa2v_clamp_range_is_ordered_nan_free_and_cut_for_fixed_point() {
    let w = |a: f32, b: f32, fixed: bool| pastate::clamp_words(a.to_bits(), b.to_bits(), fixed).map(f32::from_bits);
    // Must change nothing: an ordered pair of numbers inside the format.
    for fixed in [false, true] {
        assert_eq!(pastate::clamp_words(0f32.to_bits(), 1f32.to_bits(), fixed), [0f32.to_bits(), 1f32.to_bits()]);
        assert_eq!(pastate::clamp_words(0.25f32.to_bits(), 0.75f32.to_bits(), fixed), [0.25f32.to_bits(), 0.75f32.to_bits()]);
    }
    assert_eq!(w(-3.0, 4.0, false), [-3.0, 4.0], "a float attachment keeps the range");
    assert_eq!(w(-3.0, 4.0, true), [0.0, 1.0], "a fixed-point attachment cuts it");
    assert_eq!(w(0.9, 0.1, false), [0.1, 0.9], "reversed");
    assert_eq!(w(0.9, 0.1, true), [0.1, 0.9]);
    assert_eq!(w(f32::NAN, 0.5, false), [-f32::MAX, 0.5]);
    assert_eq!(w(f32::NAN, 0.5, true), [0.0, 0.5]);
    assert_eq!(w(0.5, f32::NAN, false), [0.5, f32::MAX]);
    assert_eq!(w(0.5, f32::NAN, true), [0.5, 1.0]);
    assert_eq!(w(f32::NAN, f32::NAN, true), [0.0, 1.0]);
    assert_eq!(w(f32::NAN, f32::NAN, false), [-f32::MAX, f32::MAX]);
    // Through the sealed clip volume with both Z clip disables set (the clamp on): the draws the pair used to refuse are admitted.
    let depth = [0f32.to_bits(), 1f32.to_bits()];
    let clip = 1 << 19 | 3 << 26;
    for (a, b) in [(0.9f32, 0.1f32), (f32::NAN, 0.5), (0.5, f32::NAN), (f32::NAN, f32::NAN)] {
        assert_eq!(ds::clip_volume(clip, 0, a.to_bits(), b.to_bits(), depth), Err(ds::refusal::CLAMP_RANGE), "the pair as written is refused");
        let [lo, hi] = pastate::clamp_words(a.to_bits(), b.to_bits(), false);
        assert_eq!(ds::clip_volume(clip, 0, lo, hi, depth), Ok((true, false, false)), "{a} {b} ordered");
        assert!(ds::clamp_range(clip, lo, hi, depth).is_some() || (f32::from_bits(lo), f32::from_bits(hi)) == (0.0, 1.0));
    }
}

/// Rows 11 and 12, PA_CL_VPORT_ZSCALE and ZOFFSET: a viewport depth range outside [0, 1] on a fixed-point attachment takes the clamp to the range cut to
/// [0, 1]; a float attachment takes the range as it was; with DISABLE_VIEWPORT_CLAMP (DB_RENDER_OVERRIDE bit 16) the fixed-point case is the named
/// `viewport_depth_unclamped_fixed_point`.
#[test]
fn covpa2v_depth_range_outside_unit_takes_the_clamp_on_fixed_point() {
    let inside = [0f32.to_bits(), 1f32.to_bits()];
    let outside = [(-1f32).to_bits(), 2f32.to_bits()];
    let (zmin, zmax) = (0f32.to_bits(), 1f32.to_bits());
    assert_eq!(pastate::fixed_point_range(0, zmin, zmax, inside, true), Ok(None), "inside the format: nothing");
    assert_eq!(pastate::fixed_point_range(0, zmin, zmax, outside, false), Ok(None), "a float attachment: nothing");
    assert_eq!(pastate::fixed_point_range(1 << 16, zmin, zmax, inside, true), Ok(None), "the override matters only outside [0, 1]");
    assert_eq!(pastate::fixed_point_range(0, zmin, zmax, outside, true), Ok(Some([zmin, zmax])));
    let cut = pastate::clamp_words(0.25f32.to_bits(), 3f32.to_bits(), true);
    assert_eq!(pastate::fixed_point_range(0, cut[0], cut[1], outside, true), Ok(Some(cut)));
    assert_eq!(pastate::fixed_point_range(1 << 16, zmin, zmax, outside, true), Err(pastate::note::DEPTH_UNCLAMPED_FIXED));
    for d in [[(-0.5f32).to_bits(), 0.5f32.to_bits()], [0.5f32.to_bits(), 1.5f32.to_bits()], [f32::NAN.to_bits(), 0.5f32.to_bits()]] {
        assert!(pastate::depth_outside_unit(d));
    }
    assert!(!pastate::depth_outside_unit(inside));
    // The viewport predicate takes the range for the float attachment's rule once the draw hands it that; the transform itself is exact.
    assert_eq!(ds::viewport(0x3F, [8f32, 8.0, 8.0, 8.0, 3.0, -1.0].map(f32::to_bits), true, false), Ok([0.0, 0.0, 16.0, 16.0, -1.0, 2.0].map(f32::to_bits)));
    assert_eq!(ds::viewport(0x3F, [8f32, 8.0, 8.0, 8.0, 3.0, -1.0].map(f32::to_bits), false, false), Err(ds::refusal::VIEWPORT_DEPTH_RANGE), "the predicate's own fixture");
}

/// Row 19, PA_CL_CLIP_CNTL.CLIP_DISABLE (bit 16): no depth clip and the depth clamped (both Z clip disables), the user planes off; every other bit of the
/// word is untouched.
#[test]
fn covpa2v_clip_disable_is_no_depth_clip_and_a_clamp() {
    let depth = [0f32.to_bits(), 1f32.to_bits()];
    let base = 1u32 << 19;
    // Must change nothing: a word with the bit clear is `clip_word`'s.
    for w in [0u32, base, base | 3 << 26, base | 1 << 26, base | 1 << 18, base | 0x3F, 0x0408_0000] {
        assert_eq!(pastate::clip_normal(w, true), pastate::clip_word(w, true), "{w:#x}");
        assert_eq!(pastate::clip_normal(w, false), pastate::clip_word(w, false), "{w:#x}");
    }
    for extra in [0u32, 1 << 26, 1 << 27, 3 << 26, 0x3F, 0x15, 1 << 22, 1 << 18] {
        let clip = base | 1 << 16 | extra;
        let n = pastate::clip_normal(clip, true);
        assert_eq!(n & (1 << 16), 0);
        assert_eq!(n & 0x3F, 0, "the planes do nothing");
        assert_eq!(n & (3 << 26), 3 << 26);
        assert_eq!(n & (1 << 22), clip & (1 << 22), "the other bits stay");
        let expect_discard = clip & (1 << 22) != 0;
        let got = ds::clip_volume(n, 0, 0, 1f32.to_bits(), depth);
        // (The boundary edge flag, bit 18, is cleared for a fill draw and refused by the predicate for any other: `clip_word`.)
        assert_eq!(got, Ok((true, false, expect_discard)), "{clip:#x}");
        assert_eq!(ds::clip_volume(clip, 0, 0, 1f32.to_bits(), depth), Err(ds::refusal::CLIP_DISABLED), "the word as written is refused");
        assert_eq!(ds::clip_plane_bits(n), 0, "no clip distance for a one-sided disable");
    }
    // The clamp off (DB_RENDER_OVERRIDE.DISABLE_VIEWPORT_CLAMP) is no longer this predicate's (covdbs round: `viewport_clamp::decide` takes it with what the draw does
    // with its depth, its own tests), so the clip volume of the disable is the same with the override bit set.
    assert_eq!(ds::clip_volume(pastate::clip_normal(base | 1 << 16, true), 1 << 16, 0, 1f32.to_bits(), depth), Ok((true, false, false)));
}

/// Rows 92..95, PA_CL_GB_{VERT,HORZ}_{CLIP,DISC}_ADJ: a factor of at least 1 is no band; below 1 the band is a scissor around the viewport's centre; the
/// refused forms each have their own name.
#[test]
fn covpa2v_guard_band_below_one_is_a_scissor_of_the_band() {
    let words = [0x28BE8u32, 0x28BEC, 0x28BF0, 0x28BF4];
    let with = |vc: f32, vd: f32, hc: f32, hd: f32| {
        let mut r = Regs::new();
        for (a, v) in words.iter().zip([vc, vd, hc, hd]) {
            set(&mut r, *a, v.to_bits());
        }
        r
    };
    // Must change nothing: the factors the saves use, 1.0, and any larger one (infinity included).
    for g in [1.0f32, 1.5, 8190.0, f32::INFINITY] {
        assert_eq!(pastate::guard_band(&with(g, g, g, g), false), Ok(pastate::Band::default()), "{g}");
        assert_eq!(pastate::guard_band(&with(g, g, g, g), true), Ok(pastate::Band::default()), "{g} multisampled");
    }
    // Below one: the band, per axis (vertical = y, horizontal = x); the discard band at or above the clip band is no refusal.
    assert_eq!(pastate::guard_band(&with(0.5, 0.5, 1.0, 1.0), false), Ok(pastate::Band { x: None, y: Some(0.5) }));
    assert_eq!(pastate::guard_band(&with(1.0, 1.0, 0.25, 0.25), false), Ok(pastate::Band { x: Some(0.25), y: None }));
    assert_eq!(pastate::guard_band(&with(0.5, 0.75, 0.25, 1.0), false), Ok(pastate::Band { x: Some(0.25), y: Some(0.5) }));
    assert_eq!(pastate::guard_band(&with(0.0, 0.0, 1.0, 1.0), false), Ok(pastate::Band { x: None, y: Some(0.0) }));
    // The refusals, each by name: a number that is not one; a discard band inside the clip band or the viewport; a negative factor; multisamples.
    for (r, name) in [
        (with(f32::NAN, 1.0, 1.0, 1.0), pastate::note::GUARD_BAND_NAN),
        (with(1.0, 1.0, 1.0, f32::NAN), pastate::note::GUARD_BAND_NAN),
        (with(0.5, 0.25, 1.0, 1.0), pastate::note::GUARD_BAND_DISCARD),
        (with(2.0, 0.99, 1.0, 1.0), pastate::note::GUARD_BAND_DISCARD),
        (with(1.0, 1.0, 3.0, 0.5), pastate::note::GUARD_BAND_DISCARD),
        (with(-1.0, -1.0, 1.0, 1.0), ds::refusal::GUARD_BAND),
        (with(1.0, 1.0, f32::NEG_INFINITY, 1.0), ds::refusal::GUARD_BAND),
    ] {
        assert_eq!(pastate::guard_band(&r, false), Err(name));
    }
    assert_eq!(pastate::guard_band(&with(0.5, 0.5, 1.0, 1.0), true), Err(pastate::note::GUARD_BAND_MULTISAMPLE));
    assert_eq!(pastate::guard_band(&with(1.0, 1.0, 0.5, 0.5), true), Err(pastate::note::GUARD_BAND_MULTISAMPLE));
    // The raster table no longer reads the four words when the draw hands them to `guard_band`; the sealed form with `Handled::NONE` refuses as it did.
    for (a, v, ok) in [(0x28BE8u32, 0.5f32, false), (0x28BEC, f32::NAN, false), (0x28BF0, 0.1, false), (0x28BF4, 0.99, false), (0x28BE8, 2.0, true)] {
        let mut r = baseline();
        set(&mut r, a, v.to_bits());
        assert_eq!(ds::raster_registers_handled(&r, false, false, false, ds::Handled::PASS_TWO), Ok(()), "{a:#x} = {v}");
        assert_eq!(ds::raster_registers_handled(&r, false, false, false, ds::Handled::NONE).is_ok(), ok, "{a:#x} = {v}");
    }
    // The band as a scissor: a viewport x 100, y 50, 200 wide and 100 high has its centre at (200, 100); half a width 0.5 is 50 pixels, 0.25 is 25.
    let viewport = [100f32, 50.0, 200.0, 100.0, 0.0, 1.0].map(f32::to_bits);
    let big = (0, 0, 1920, 1080);
    assert_eq!(pastate::band_scissor(big, viewport, pastate::Band::default()), big, "no band: the scissor as it is");
    assert_eq!(pastate::band_scissor(big, viewport, pastate::Band { x: Some(0.5), y: None }), (150, 0, 250, 1080));
    assert_eq!(pastate::band_scissor(big, viewport, pastate::Band { x: None, y: Some(0.5) }), (0, 75, 1920, 125));
    assert_eq!(pastate::band_scissor(big, viewport, pastate::Band { x: Some(0.5), y: Some(0.25) }), (150, 87, 250, 112), "pixel centres: the near edge's is covered, the far edge's not");
    // A flipped viewport (negative height) has the same centre and size; a scissor already inside the band is not widened.
    let flipped = [100f32, 150.0, 200.0, -100.0, 0.0, 1.0].map(f32::to_bits);
    assert_eq!(pastate::band_scissor(big, flipped, pastate::Band { x: None, y: Some(0.5) }), (0, 75, 1920, 125));
    assert_eq!(pastate::band_scissor((160, 80, 240, 120), viewport, pastate::Band { x: Some(0.5), y: Some(0.5) }), (160, 80, 240, 120));
    // A zero band keeps no pixel centre but an exact hit.
    let (x0, _, x1, _) = pastate::band_scissor(big, viewport, pastate::Band { x: Some(0.0), y: None });
    assert_eq!(x1 - x0, 0);
}

/// Rows 21, 22 and 23, PA_CL_CLIP_CNTL.DIS_CLIP_ERR_DETECT (bit 20), DX_LINEAR_ATTR_CLIP_ENA (bit 24) and VTE_VPORT_PROVOKE_DISABLE (bit 25): every value of
/// each is taken by the raster table; the census lines name the states with a result Vulkan's state does not carry exactly or no effect.
#[test]
fn covpa2v_clip_bits_are_free_and_counted() {
    for (row, addr, lo) in [("ctx-0525", 0x28810u32, 20u32), ("ctx-0528", 0x28810, 24), ("ctx-0529", 0x28810, 25), ("ctx-0910", 0x28BE4, 0)] {
        let f = field(row);
        assert_eq!((f.addr, f.lo, f.bits, f.kind), (addr, lo, 1, Kind::Free), "{row}");
        for v in 0..2 {
            for spi in [0x2u32, 0x70, 0x1302] {
                let mut r = baseline();
                put(&mut r, f, v);
                set(&mut r, pastate::SPI_PS_INPUT_ENA, spi);
                assert_eq!(ds::raster_registers(&r, true, true), Ok(()), "{row} = {v} spi {spi:#x}");
            }
        }
    }
    let notes = |clip: u32, spi: u32, vs_out: u32| {
        let mut n = Vec::new();
        pastate::clip_notes(clip, spi, vs_out, &mut n);
        n
    };
    // The game's words count nothing: DX_LINEAR set (RADV's value) or no linear input; no other bit.
    assert!(notes(0x0408_0000, 0x302, 0).is_empty());
    assert!(notes(0x0008_0000, 0x302, 0).is_empty(), "DX_LINEAR_ATTR_CLIP_ENA clear with no linear input");
    assert!(notes(0x0008_0000, 0x70, 0x0124_0000).len() == 1);
    // Each bit alone.
    assert_eq!(notes(1 << 20, 0x2, 0), [pastate::note::CLIP_ERROR_DETECT]);
    assert_eq!(notes(1 << 16, 0x2, 0), [pastate::note::CLIP_DISABLED_W]);
    assert!(notes(0x0100_0000, 0x10, 0).is_empty(), "DX_LINEAR set with a linear input: Vulkan's rule exactly");
    assert_eq!(notes(0, 0x10, 0), [pastate::note::LINEAR_ATTR_CLIP_SPACE]);
    assert_eq!(notes(0, 0x20, 0), [pastate::note::LINEAR_ATTR_CLIP_SPACE]);
    assert_eq!(notes(0, 0x40, 0), [pastate::note::LINEAR_ATTR_CLIP_SPACE]);
    // The provoke bit counts only with a vertex stage that writes the viewport index (PA_CL_VS_OUT_CNTL bits 19 and 21).
    assert!(notes(1 << 25, 0x2, 0).is_empty(), "no viewport index: every vertex uses viewport 0");
    assert_eq!(notes(1 << 25 | 1 << 24, 0x2, 1 << 19 | 1 << 21), [pastate::note::VTE_VIEWPORT_PER_VERTEX]);
    assert!(notes(1 << 24, 0x2, 1 << 19 | 1 << 21).is_empty(), "the bit clear: the default provoking vertex's index");
}

// ---------------------------------------------------------------------------------------------
// covpa2v2: the second forms of the rasterizer state.
// ---------------------------------------------------------------------------------------------

fn rig_area() -> (u32, u32) {
    (1920, 1080)
}

fn rig_regs(vte: u32, clip: u32) -> Regs {
    let mut r = baseline();
    set(&mut r, 0x28818, vte);
    set(&mut r, 0x28810, clip);
    put_viewport(&mut r, 0, [960.0, 960.0, -540.0, 540.0, 0.5, 0.5]);
    for k in 0..24 {
        set(&mut r, 0x285BC + 4 * k, (k as f32 + 1.0).to_bits());
    }
    set(&mut r, 0x2861C, 0.25f32.to_bits());
    r
}

fn rig_form(r: &Regs, offer: Offer) -> Result<PaForm, &'static str> {
    let clip_n = pastate::clip_normal(r.ctx[(0x28810 - 0x28000) as usize / 4], true);
    let g = pastate::geometry(r, 0, rig_area(), || true);
    pastate::pa_form(r, clip_n, &g, false, || offer)
}

fn full_offer() -> Offer {
    Offer { clip_distance: true, cull_distance: true, max_clip: 8, max_cull: 8, max_combined: 8, ..Offer::default() }
}

use super::pastate::PaForm;
use rdna::translate::posexport::Offer;

/// Rows COVPA-0013..0018 and 0024: each user plane enable alone, the cull-only bit, CLIP_DISABLE, a device with too few distances (the draw's own enables are then the planes
/// declared, else a named stop), and the draw with none of them (must change nothing: the default form).
#[test]
fn covpa2v2_user_planes_every_enable_bit_cull_only_and_clip_disable() {
    for k in 0..6u32 {
        let r = rig_regs(0x43F, 0x0408_0000 | 1 << k);
        let f = rig_form(&r, full_offer()).unwrap();
        assert_eq!(f.ucp, 0x3F, "plane {k}: one form serves every enable");
        assert!(!f.prog_near && !f.xform && !f.persp_off);
        // Eight clip distances in all: the two Z planes and six user planes fit exactly.
        let tight = Offer { max_clip: 8, max_combined: 8, ..full_offer() };
        assert_eq!(rig_form(&r, tight).unwrap().ucp, 0x3F);
        // Six: the draw's own enable (one plane) is declared instead.
        let small = Offer { max_clip: 6, max_combined: 6, ..full_offer() };
        assert_eq!(rig_form(&r, small).unwrap().ucp, 1 << k, "plane {k}: the draw's own enable");
        // None fits: the device's named stop.
        let none = Offer { max_clip: 2, max_combined: 2, ..full_offer() };
        assert_eq!(rig_form(&r, none), Err(pastate::form_refusal::DEVICE_MAX_CLIP));
        let off = Offer { clip_distance: false, ..full_offer() };
        assert_eq!(rig_form(&r, off), Err(pastate::form_refusal::DEVICE_CLIP));
    }
    // The cull-only bit: the planes are cull distances.
    let r = rig_regs(0x43F, 0x0408_0000 | 1 << 17 | 1);
    assert_eq!(rig_form(&r, full_offer()).unwrap().ucp, 0xBF);
    assert_eq!(rig_form(&r, Offer { cull_distance: false, ..full_offer() }), Err(pastate::form_refusal::DEVICE_CULL));
    // CLIP_DISABLE (bit 16): the clipper is off, so no user plane clips (`clip_normal`).
    let r = rig_regs(0x43F, 0x0408_0000 | 1 << 16 | 0x3F);
    assert_eq!(rig_form(&r, full_offer()).unwrap().ucp, 0);
    // Must change nothing: none of the states is the default form, which the translator keeps byte for byte.
    let r = rig_regs(0x43F, 0x0408_0000);
    assert_eq!(rig_form(&r, full_offer()), Ok(PaForm::default()));
    assert_eq!(rig_form(&r, Offer::default()), Ok(PaForm::default()), "a device with nothing: no form, no stop");
}

/// Row COVPA-0024: ZCLIP_PROG_NEAR_ENA (bit 28) with the near plane on is the programmable near plane; with ZCLIP_NEAR_DISABLE (bit 26) it is not; the plane's distance is not a number: named.
#[test]
fn covpa2v2_prog_near_every_combination() {
    for (clip, want) in [(0x0008_0000u32 | 1 << 28, true), (0x0008_0000 | 1 << 28 | 1 << 26, false), (0x0008_0000 | 1 << 27 | 1 << 28, true), (0x0008_0000, false)] {
        let f = rig_form(&rig_regs(0x43F, clip), full_offer()).unwrap();
        assert_eq!(f.prog_near, want, "clip {clip:#x}");
    }
    let mut r = rig_regs(0x43F, 0x0008_0000 | 1 << 28);
    set(&mut r, 0x2861C, f32::NAN.to_bits());
    assert_eq!(rig_form(&r, full_offer()), Err(pastate::form_refusal::PROG_NEAR_NOT_FINITE));
    // The sealed clip word the draw hands the predicates: Vulkan's depth clip off, the clamp on, the programmable enable cleared.
    let kept = pastate::clip_for_form(0x0008_0000 | 1 << 28, PaForm { prog_near: true, ..PaForm::default() });
    assert_eq!(kept & (3 << 26), 3 << 26);
    assert_eq!(kept & (1 << 28), 0);
    // Without a form: untouched.
    assert_eq!(pastate::clip_for_form(0x0408_0000, PaForm::default()), 0x0408_0000);
}

/// Rows COVPA-0039..0041: VTX_XY_FMT (bit 8), VTX_Z_FMT (bit 9) and VTX_W0_FMT (bit 10) in every combination. The words RADV writes (0x43F) change nothing; every other
/// combination of the format bits is the position transform on the render area.
#[test]
fn covpa2v2_vertex_formats_every_combination() {
    for fmt in 0..8u32 {
        let vte = 0x3F | (fmt & 1) << 8 | (fmt >> 1 & 1) << 9 | (fmt >> 2 & 1) << 10;
        let r = rig_regs(vte, 0x0408_0000);
        let g = pastate::geometry(&r, 0, rig_area(), || true);
        let plain = vte & 0x300 == 0 && vte & 0x400 != 0;
        assert_eq!(g.xform.is_some(), !plain, "vte {vte:#x}");
        let f = rig_form(&r, full_offer()).unwrap();
        assert_eq!(f.xform, !plain);
        assert_eq!(f.xy_clip, vte & 0x100 != 0, "xy planes only for the window-space xy format");
        if !plain {
            // The viewport the transform hands Vulkan is the render area, depth 0 to 1.
            assert_eq!(g.words.map(f32::from_bits), [960.0, 960.0, 540.0, 540.0, 1.0, 0.0], "vte {vte:#x}");
        }
    }
    // Must change nothing: RADV's word.
    let r = rig_regs(0x43F, 0x0408_0000);
    assert_eq!(rig_form(&r, full_offer()), Ok(PaForm::default()));
    // CLIP_DISABLE: no x and y planes.
    let r = rig_regs(0x73F, 0x0408_0000 | 1 << 16);
    assert!(!rig_form(&r, full_offer()).unwrap().xy_clip);
}

/// Rows COVPA-0007 and 0009: a mirrored x and a zero scale of a primitive with a length are the transform; a zero scale of a plain triangle still draws nothing.
#[test]
fn covpa2v2_mirror_and_zero_scale_take_the_transform() {
    let mut r = rig_regs(0x43F, 0x0408_0000);
    put_viewport(&mut r, 0, [-960.0, 960.0, -540.0, 540.0, 0.5, 0.5]);
    assert!(pastate::geometry(&r, 0, rig_area(), || true).xform.is_some(), "negative XSCALE");
    put_viewport(&mut r, 0, [0.0, 960.0, -540.0, 540.0, 0.5, 0.5]);
    let g = pastate::geometry(&r, 0, rig_area(), || true);
    assert!(g.xform.is_none() && g.discard.is_some(), "a plain triangle with a zero scale draws nothing");
    let g = pastate::geometry(&r, 0, rig_area(), || false);
    assert!(g.xform.is_some() && g.discard.is_none(), "a line or point with a zero scale takes the transform");
}

/// Rows COVPA-0007 and 0009 under the conservative overestimate mode (covpa2v3): the zero x or y scale of any primitive is the vertex form's transform on the render area
/// (no more `viewport_scale_unusable`), with the degenerate primitives named for the device (`pastate::degenerate`); the underestimate keeps the refusal; with the mode off
/// nothing changes (a plain triangle draws nothing, a line takes the transform with no degenerate request).
#[test]
fn covpa2v3_zero_scale_under_overestimate_is_the_transform_with_a_device_request() {
    let mut over = rig_regs(0x43F, 0x0408_0000);
    set(&mut over, 0x28C4C, pastate::OVER_WORD);
    set(&mut over, 0x28804, 4 << 24);
    set(&mut over, 0x28BE0, 1 << 4);
    let mut under = rig_regs(0x43F, 0x0408_0000);
    set(&mut under, 0x28C4C, pastate::UNDER_WORD);
    set(&mut under, 0x28804, 4 << 24);
    set(&mut under, 0x28BE0, 1 << 4);
    let off = rig_regs(0x43F, 0x0408_0000);
    for (word, label) in [(0usize, "x"), (2, "y")] {
        let mut w = [-960.0f32, 960.0, -540.0, 540.0, 0.5, 0.5];
        w[0] = 960.0;
        w[word] = 0.0;
        let area = rig_area();
        for r in [&over, &under, &off] {
            let mut r = r.clone();
            put_viewport(&mut r, 0, w);
            r.set(Space::Uc, 0x242, 4);
            set(&mut r, 0x28814, 0);
            let kind = pastate::conservative(&r);
            let g = pastate::geometry(&r, 0, area, || pastate::plain_triangles(&r));
            match kind {
                Ok(pastate::Conservative::Over) => {
                    assert!(g.xform.is_some() && g.discard.is_none(), "{label}: overestimate takes the transform");
                    let tri = |topology, polygon| pastate::degenerate(&g, pastate::Conservative::Over, topology, polygon);
                    use ash::vk::{PolygonMode as P, PrimitiveTopology as T};
                    assert_eq!(tri(T::TRIANGLE_LIST, P::FILL), pastate::Degenerate::Triangles);
                    assert_eq!(tri(T::TRIANGLE_STRIP, P::FILL), pastate::Degenerate::Triangles);
                    assert_eq!(tri(T::TRIANGLE_LIST, P::LINE), pastate::Degenerate::Lines);
                    assert_eq!(tri(T::TRIANGLE_LIST, P::POINT), pastate::Degenerate::None);
                    assert_eq!(tri(T::LINE_LIST, P::FILL), pastate::Degenerate::Lines);
                    assert_eq!(tri(T::LINE_STRIP, P::FILL), pastate::Degenerate::Lines);
                    assert_eq!(tri(T::POINT_LIST, P::FILL), pastate::Degenerate::None);
                    assert_eq!(pastate::degenerate(&g, pastate::Conservative::Off, T::TRIANGLE_LIST, P::FILL), pastate::Degenerate::None, "no overestimate");
                    assert_eq!(pastate::degenerate(&g, pastate::Conservative::Under, T::TRIANGLE_LIST, P::FILL), pastate::Degenerate::None, "underestimate");
                }
                Ok(pastate::Conservative::Under) => {
                    assert!(g.xform.is_none() && g.discard.is_none(), "{label}: the underestimate keeps the viewport's refusal");
                }
                _ => assert!(g.xform.is_none() && g.discard.is_some(), "{label}: a plain triangle with the mode off draws nothing"),
            }
        }
        // A nonzero scale asks nothing, whatever the mode.
        let mut r = over.clone();
        put_viewport(&mut r, 0, [960.0, 960.0, -540.0, 540.0, 0.5, 0.5]);
        let g = pastate::geometry(&r, 0, area, || false);
        assert_eq!(pastate::degenerate(&g, pastate::Conservative::Over, ash::vk::PrimitiveTopology::TRIANGLE_LIST, ash::vk::PolygonMode::FILL), pastate::Degenerate::None);
        // A mirrored x under the overestimate: the transform, but no degenerate primitive.
        put_viewport(&mut r, 0, [-960.0, 960.0, -540.0, 540.0, 0.5, 0.5]);
        let g = pastate::geometry(&r, 0, area, || false);
        assert!(g.xform.is_some());
        assert_eq!(pastate::degenerate(&g, pastate::Conservative::Over, ash::vk::PrimitiveTopology::TRIANGLE_LIST, ash::vk::PolygonMode::FILL), pastate::Degenerate::None);
    }
}

/// Row COVPA-0029: PERSP_CORR_DIS with a perspective barycentric input; the sealed assembly check sees the word without the bit.
#[test]
fn covpa2v2_persp_off_needs_the_linear_form() {
    let mut r = baseline();
    set(&mut r, 0x28814, 1 << 20);
    set(&mut r, 0x286CC, 0x2);
    assert!(pastate::persp_off(&r));
    set(&mut r, 0x286CC, 0x10);
    assert!(!pastate::persp_off(&r), "a linear barycentric input only: the bit reads nothing");
    set(&mut r, 0x28814, 0);
    set(&mut r, 0x286CC, 0x2);
    assert!(!pastate::persp_off(&r), "bit clear: nothing");
    let served = PaForm { persp_off: true, ..PaForm::default() };
    assert_eq!(pastate::mode_for_form(1 << 20 | 5, served), 5);
    assert_eq!(pastate::mode_for_form(1 << 20 | 5, PaForm::default()), 1 << 20 | 5);
}

/// The block the draw writes is the layout the translator reads (`rdna::translate::VF_*`).
#[test]
fn covpa2v2_block_layout_is_the_translators() {
    use rdna::translate::{VERTEX_FORM_DWORDS, VF_CONTROL, VF_NEAR_A, VF_NEAR_B, VF_PLANES, VF_TARGET, VF_VIEWPORT, VF_VTE};
    let r = rig_regs(0x73F, 0x0008_0000 | 1 << 2 | 1 << 28);
    let form = rig_form(&r, full_offer()).unwrap();
    let g = pastate::geometry(&r, 0, rig_area(), || true);
    let clip_n = pastate::clip_normal(0x0008_0000 | 1 << 2 | 1 << 28, true);
    let b = pastate::vertex_block(&r, form, clip_n, rig_area(), &g, false);
    assert_eq!(b.len() as u32, VERTEX_FORM_DWORDS);
    assert_eq!(f32::from_bits(b[VF_PLANES as usize + 4 * 2]), 9.0, "plane 2's first word");
    assert_eq!(b[VF_CONTROL as usize], 1 << 2 | 1 << 6, "plane 2 acts; the xy planes");
    assert_eq!((f32::from_bits(b[VF_NEAR_A as usize]), f32::from_bits(b[VF_NEAR_B as usize])), (1.0, -0.25));
    assert_eq!(b[VF_VTE as usize], 0x73F);
    assert_eq!(f32::from_bits(b[VF_VIEWPORT as usize]), 960.0);
    assert_eq!(f32::from_bits(b[VF_TARGET as usize]), 2.0 / 1920.0);
    // A draw with no form writes a zero block (the layout's size is the translator's).
    let zero = pastate::vertex_block(&r, PaForm::default(), clip_n, rig_area(), &pastate::geometry(&rig_regs(0x43F, 0), 0, rig_area(), || true), false);
    assert_eq!(zero[VF_VTE as usize], 0);
}

/// The draw with none of the new state asks for no form and notes nothing.
#[test]
fn covpa2v2_no_new_state_no_form() {
    let r = rig_regs(0x43F, 0x0408_0000);
    assert_eq!(rig_form(&r, full_offer()), Ok(PaForm::default()));
    let mut n = Vec::new();
    pastate::form_notes(&r, rig_area(), &mut n);
    assert!(n.is_empty(), "{n:?}");
    let r = rig_regs(0x43F, 0x0408_0000 | 1);
    pastate::form_notes(&r, rig_area(), &mut n);
    assert!(n.is_empty() || n == [pastate::form_note::UCP_WITH_OWN_CLIP]);
}
