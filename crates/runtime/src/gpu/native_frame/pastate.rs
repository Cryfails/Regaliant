//! The rasterizer, viewport, clip and scissor state of a draw that is not in `drawstate`'s tables (the part `covpa`): the words of the
//! pixel stage's inputs that decide whether a clip rule is read, the one clip word the polygon mode changes the meaning of, and the three
//! states that have a Vulkan form of their own: the clip rectangles (`cliprect`), the line stipple (`line_stipple`) and the conservative
//! rasterization mode (`conservative`). Sources: AMD's register database (Mesa `gfx103.json`) for the fields, and RADV
//! (`radv_emit_clip_rects_state`, `radv_emit_raster_state`, `radv_emit_msaa_state` in `radv_cmd_buffer.c`) for what each Vulkan state writes,
//! which is what that register value means in Vulkan.
//!
//! Each function is a handful of bit operations per draw, with no allocation for a draw that uses none of the three.

use super::regs::Regs;
use super::targets::ctx;
pub(in crate::gpu) use crate::gpu::native_pass::direct::part::Conservative;
use crate::gpu::native_pass::direct::part::{DiscardRects, LineStipple, PaEmit};
use ash::vk;

/// Refusal names of this module (stable: the replay's hole files are matched by them).
pub mod refusal {
    /// A clip rectangle rule other than pass-all that is a rectangle test, with a nonzero PA_SC_WINDOW_OFFSET: no source says whether the clip rectangles
    /// take the window offset (the window scissor does, by its WINDOW_OFFSET_DISABLE bit; the clip rectangle registers have no such bit).
    pub const CLIPRECT_WINDOW_OFFSET: &str = "cliprect_with_window_offset";
    /// A line stipple state RADV never writes for a Vulkan state: another reset mode, the other bit order, reserved bits, the texture-coordinate stipple
    /// registers, or stipple on the edges of a polygon (the Vulkan stipple text names line segments).
    pub const LINE_STIPPLE_UNSOURCED: &str = "line_stipple_unsourced";
    /// A conservative rasterization word that is neither the off form nor one of the two words RADV writes for Vulkan's overestimate and underestimate.
    pub const CONSERVATIVE_WORD: &str = "conservative_word_unsourced";
    /// PA_SU_SC_MODE_CNTL.POLY_OFFSET_PARA_ENABLE set on a draw of line or point primitives with a depth plane and a nonzero polygon offset word: Vulkan's depth
    /// bias is a polygon's (primsrast, Depth Bias); a line or point gets none. The D3D rule (the offset of a line or point from its own slope) in the
    /// translated vertex stage would be AMD's bias math in a shader variant (not native), so the draw is named.
    pub const DEPTH_BIAS_LINE_POINT: &str = "depth_bias_line_point_primitive";
    /// PA_SC_MODE_CNTL_1.KILL_PIX_POST_HI_Z set with DB_SHADER_CONTROL.EXEC_ON_HIER_FAIL: the game asks the pixel stage to run where the hierarchical Z test fails
    /// (a stage that writes memory, RADV `radv_shader_graphics.c`) and to kill those pixels; no source orders the two.
    pub const KILL_PIX_POST_HIZ: &str = "kill_pix_post_hiz_exec_on_hier_fail";
    /// PA_SC_BINNER_CNTL_0.BIN_MAPPING_MODE (bits 30:29) of 3: the register database (`gfx103.json`) names 0 NONE, 1 RTA_INDEX and 2 POPS only.
    pub const BINNER_MAPPING_UNDEFINED: &str = "binner_mapping_undefined";
}

const SU_SC_MODE_CNTL: u32 = 0x28814;
const SHADER_CONTROL: u32 = 0x2880C;
const MODE_CNTL_1: u32 = 0x28A4C;
const BINNER_CNTL_0: u32 = 0x28C44;
/// PA_SU_POLY_OFFSET_FRONT_SCALE, _FRONT_OFFSET, _BACK_SCALE, _BACK_OFFSET: the four polygon offset words (the clamp, 0x28B7C, is no offset by itself).
const POLY_OFFSET_WORDS: [u32; 4] = [0x28B80, 0x28B84, 0x28B88, 0x28B8C];

/// POLY_OFFSET_PARA_ENABLE (PA_SU_SC_MODE_CNTL bit 13, best evidence: the field's name, the offset of parallel lines and points): inert unless the draw rasterizes
/// line or point primitives (a line or point topology; every polygon mode of a triangle topology takes Vulkan's polygon bias, RADV `radv_emit_raster_state`
/// writes the front and back enables from `depthBiasEnable` for every mode), has a depth plane to bias, and has a nonzero offset word. Then
/// `depth_bias_line_point_primitive`. Cost: one bit test; the topology compare and four loads only with the bit set.
pub fn para_bias(regs: &Regs, topology: vk::PrimitiveTopology, depth: bool) -> Result<(), &'static str> {
    if ctx(regs, SU_SC_MODE_CNTL) & (1 << 13) == 0 || !depth {
        return Ok(());
    }
    use vk::PrimitiveTopology as T;
    let line_or_point = matches!(topology, T::POINT_LIST | T::LINE_LIST | T::LINE_STRIP | T::LINE_LIST_WITH_ADJACENCY | T::LINE_STRIP_WITH_ADJACENCY);
    if line_or_point && POLY_OFFSET_WORDS.iter().any(|&a| ctx(regs, a) != 0) {
        return Err(refusal::DEPTH_BIAS_LINE_POINT);
    }
    Ok(())
}

/// KILL_PIX_POST_HI_Z (PA_SC_MODE_CNTL_1 bit 14) is inert unless DB_SHADER_CONTROL.EXEC_ON_HIER_FAIL (bit 9) is set; BIN_MAPPING_MODE (PA_SC_BINNER_CNTL_0
/// bits 30:29) is scheduling for 0, 1 and 2 (Vulkan's rasterization order and fragment shader interlock hold without it: RADV never writes the field) and
/// undefined for 3. Cost: three loads and three bit tests.
pub fn scheduling(regs: &Regs) -> Result<(), &'static str> {
    if ctx(regs, MODE_CNTL_1) & (1 << 14) != 0 && ctx(regs, SHADER_CONTROL) & (1 << 9) != 0 {
        return Err(refusal::KILL_PIX_POST_HIZ);
    }
    if (ctx(regs, BINNER_CNTL_0) >> 29) & 3 == 3 {
        return Err(refusal::BINNER_MAPPING_UNDEFINED);
    }
    Ok(())
}

/// The fields this module takes with no Vulkan state and no effect on the result (`drawstate::Kind::Free` rows of covpa2r), each as its census name:
/// (name, register, mask). Hardware names only: the source of each is the comment of its row in `drawstate::FIELDS`.
const INERT: [(&str, u32, u32); 17] = [
    ("pa_inert:POLY_OFFSET_PARA_ENABLE", SU_SC_MODE_CNTL, 1 << 13),
    ("pa_inert:MULTI_PRIM_IB_ENA", SU_SC_MODE_CNTL, 1 << 21),
    ("pa_inert:RIGHT_TRIANGLE_ALTERNATE_GRADIENT_REF", SU_SC_MODE_CNTL, 1 << 22),
    ("pa_inert:NEW_QUAD_DECOMPOSITION", SU_SC_MODE_CNTL, 1 << 23),
    ("pa_inert:ZMM_LINE_EXTENT", MODE_CNTL_1, 1 << 11),
    ("pa_inert:ZMM_LINE_OFFSET", MODE_CNTL_1, 1 << 12),
    ("pa_inert:ZMM_RECT_EXTENT", MODE_CNTL_1, 1 << 13),
    ("pa_inert:KILL_PIX_POST_HI_Z", MODE_CNTL_1, 1 << 14),
    ("pa_inert:KILL_PIX_POST_DETAIL_MASK", MODE_CNTL_1, 1 << 15),
    ("pa_inert:PS_ITER_SAMPLE", MODE_CNTL_1, 1 << 16),
    ("pa_inert:MULTI_GPU_SUPERTILE_ENABLE", MODE_CNTL_1, 1 << 18),
    ("pa_inert:GPU_ID_OVERRIDE_ENABLE", MODE_CNTL_1, 1 << 19),
    ("pa_inert:GPU_ID_OVERRIDE", MODE_CNTL_1, 0xF << 20),
    ("pa_inert:MULTI_GPU_PRIM_DISCARD_ENABLE", MODE_CNTL_1, 1 << 24),
    ("pa_inert:BIN_MAPPING_MODE", BINNER_CNTL_0, 3 << 29),
    ("pa_inert:NULL_SQUAD_AA_MASK_ENABLE", CONSERVATIVE, 1 << 20),
    ("pa_inert:USE_VTX_GS_CUT_FLAG", 0x2881C, 1 << 25),
];

/// The census names of the inert fields a draw holds set (a value other than the console's clear state, where every field of the table is 0): one call per
/// draw inside the census hook only (`C::ENABLED`), so a shipping run reads none of it. PS_ITER_SAMPLE is inert for one sample only (a multisampled draw's is
/// `msaa::decide`'s). Refused values are named by their refusal and not repeated here.
pub fn census_rows(regs: &Regs, samples: u32, mut note: impl FnMut(&'static str)) {
    for (name, addr, mask) in INERT {
        if ctx(regs, addr) & mask != 0 && (samples == 1 || name != "pa_inert:PS_ITER_SAMPLE") {
            note(name);
        }
    }
}

/// SPI_PS_INPUT_ENA (byte address 0x286CC): the pixel stage's enabled inputs (`gfx103.json` type SPI_PS_INPUT_ENA).
pub const SPI_PS_INPUT_ENA: u32 = 0x286CC;

/// Whether the pixel stage has a linear (noperspective) barycentric input: LINEAR_SAMPLE_ENA, LINEAR_CENTER_ENA or LINEAR_CENTROID_ENA
/// (SPI_PS_INPUT_ENA bits 4, 5 and 6, `gfx103.json`). Only such a draw reads PA_CL_CLIP_CNTL.DX_LINEAR_ATTR_CLIP_ENA (`drawstate::Need::LinearInputs`).
pub fn linear_inputs(ps_input_ena: u32) -> bool {
    ps_input_ena & 0x70 != 0
}

/// PA_CL_CLIP_CNTL.BOUNDARY_EDGE_FLAG_ENA (bit 18) is the boundary edge flag the line and point polygon modes draw by: in the fill polygon mode no edge
/// is drawn by it, so the bit is inert there (the same reading and source as `drawstate::vs_out_outputs` for USE_VTX_EDGE_FLAG: Vulkan, primsrast,
/// Polygon Mode: "VK_POLYGON_MODE_LINE specifies that polygon edges are drawn as line segments"). Returns the clip word `drawstate::clip_volume`
/// reads: bit 18 cleared for a fill draw, the word as it is for any other (where `boundary_edge_flag` still refuses it). Cost: one bit test.
pub fn clip_word(clip: u32, fill: bool) -> u32 {
    if fill { clip & !(1 << 18) } else { clip }
}

/// The register at `addr` when it has been written, else the named refusal (the registers these rules read only when a state is on are not in
/// `regvalid`'s always-applied list, so their proof is asked here: an unwritten one is never read as the zero it holds).
fn proven(regs: &Regs, addr: u32, name: &'static str) -> Result<u32, &'static str> {
    if regs.proven_addr(addr) { Ok(ctx(regs, addr)) } else { Err(name) }
}

const CLIPRECT_NAMES: [&str; 8] = [
    "register_unwritten:PA_SC_CLIPRECT_0_TL", "register_unwritten:PA_SC_CLIPRECT_0_BR", "register_unwritten:PA_SC_CLIPRECT_1_TL",
    "register_unwritten:PA_SC_CLIPRECT_1_BR", "register_unwritten:PA_SC_CLIPRECT_2_TL", "register_unwritten:PA_SC_CLIPRECT_2_BR",
    "register_unwritten:PA_SC_CLIPRECT_3_TL", "register_unwritten:PA_SC_CLIPRECT_3_BR",
];

/// PA_SC_WINDOW_OFFSET (byte address 0x28200).
const WINDOW_OFFSET: u32 = 0x28200;
/// PA_SC_CLIPRECT_RULE (0x2820C); the rectangles are PA_SC_CLIPRECT_n_TL at 0x28210 + 8 n and _BR at 0x28214 + 8 n.
const CLIPRECT_RULE: u32 = 0x2820C;
const CLIPRECT_0: u32 = 0x28210;

/// Bit `i` of a clip rectangle rule is the verdict for a pixel whose set of containing rectangles is `i` (bit n of `i`: inside rectangle n).
/// The three tests Vulkan has for a set `s` of rectangles: inside all of them (the scissor, intersected), inside any (discard rectangles, inclusive mode)
/// and inside none (discard rectangles, exclusive mode). RADV writes the rule of a discard rectangle state the same way
/// (`radv_emit_clip_rects_state`: with the extension off 0xFFFF; on, bit `i` set when `i & (1 << count) - 1` is not 0 for the inclusive mode, and 0 for
/// the exclusive mode). Evaluated at compile time.
const fn truth(kind: u8, s: u32) -> u32 {
    let mut rule = 0;
    let mut i = 0;
    while i < 16 {
        let pass = match kind {
            0 => i & s == s,
            1 => i & s != 0,
            _ => i & s == 0,
        };
        if pass {
            rule |= 1 << i;
        }
        i += 1;
    }
    rule
}

/// The truth table of a test over a set, for the tests (`kind` 0 inside all, 1 inside any, 2 inside none).
#[cfg(test)]
pub fn truth_for_test(kind: u8, set: u32) -> u32 {
    truth(kind, set)
}

const fn table(kind: u8) -> [u16; 16] {
    let mut t = [0; 16];
    let mut s = 1;
    while s < 16 {
        t[s as usize] = truth(kind, s) as u16;
        s += 1;
    }
    t
}

/// The rules of the three tests over each non-empty set of the four rectangles (index: the set's bit mask; entry 0 unused).
const ALL_OF: [u16; 16] = table(0);
const ANY_OF: [u16; 16] = table(1);
const NONE_OF: [u16; 16] = table(2);

/// The rectangle test a clip rectangle rule is (PA_SC_CLIPRECT_RULE.CLIP_RULE, bits 0..15).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClipForm {
    /// 0xFFFF: every pixel passes whatever the rectangles are.
    PassAll,
    /// 0x0000: no pixel passes.
    PassNone,
    /// A pixel passes inside every rectangle of the set (bit mask of rectangle numbers): the scissor intersected with them.
    InsideAll(u8),
    /// Inside at least one: VK_EXT_discard_rectangles, inclusive mode.
    InsideAny(u8),
    /// Inside none: VK_EXT_discard_rectangles, exclusive mode.
    InsideNone(u8),
}

/// The form of a clip rectangle rule: one of the 43 truth tables of the three tests over a set of the four rectangles, the pass-all and pass-none
/// rules; `None` for any other of the 65,536 (no rectangle test is Vulkan's: `cliprect_rule_unmodeled`). Cost: at most 45 compares, only for a rule
/// other than 0xFFFF.
pub fn cliprect_form(rule: u32) -> Option<ClipForm> {
    let rule = (rule & 0xFFFF) as u16;
    match rule {
        0xFFFF => return Some(ClipForm::PassAll),
        0 => return Some(ClipForm::PassNone),
        _ => {}
    }
    for s in 1..16usize {
        if ALL_OF[s] == rule {
            return Some(ClipForm::InsideAll(s as u8));
        }
    }
    for s in 1..16usize {
        if ANY_OF[s] == rule {
            return Some(ClipForm::InsideAny(s as u8));
        }
    }
    (1..16usize).find(|&s| NONE_OF[s] == rule).map(|s| ClipForm::InsideNone(s as u8))
}

/// The rule the primitive-assembly check still sees (`drawstate::assembly`'s `cliprect_rule_unmodeled`): the rule when it is no rectangle test, pass-all
/// when `cliprect` decides it. Cost: `cliprect_form`.
pub fn unmodeled_rule(rule: u32) -> u32 {
    if cliprect_form(rule).is_some() { 0xFFFF } else { rule }
}

/// The clip rectangles of a draw as Vulkan states them: an intersection to apply to every scissor of the draw (x0, y0, x1, y1), and the discard rectangles.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClipRects {
    pub scissor: Option<[i32; 4]>,
    pub discard: Option<DiscardRects>,
}

/// PA_SC_CLIPRECT_n_TL (TL_X bits 0..14, TL_Y bits 16..30) and _BR (BR_X, BR_Y the same; exclusive: RADV writes `offset + extent`) as x0, y0, x1, y1.
fn rectangle(regs: &Regs, n: u32) -> Result<[i32; 4], &'static str> {
    let tl = proven(regs, CLIPRECT_0 + 8 * n, CLIPRECT_NAMES[2 * n as usize])?;
    let br = proven(regs, CLIPRECT_0 + 8 * n + 4, CLIPRECT_NAMES[2 * n as usize + 1])?;
    Ok([(tl & 0x7FFF) as i32, ((tl >> 16) & 0x7FFF) as i32, (br & 0x7FFF) as i32, ((br >> 16) & 0x7FFF) as i32])
}

/// The clip rectangles of a draw: pass-all reads nothing; any other rule is read with its rectangles (the set it names), exact as Vulkan's scissor
/// (inside every rectangle, and the empty scissor for pass-none) or its discard rectangles (inside any, inside none). A rule that is no rectangle test is
/// `drawstate::refusal::CLIPRECT_RULE`; one with a nonzero window offset `cliprect_with_window_offset`; a device without the extension, or with fewer
/// rectangles than the set, is `State::validate`'s named stop. Cost: one compare for pass-all (every draw of the saves).
pub fn cliprect(regs: &Regs) -> Result<ClipRects, &'static str> {
    let rule = ctx(regs, CLIPRECT_RULE);
    if rule & 0xFFFF == 0xFFFF {
        return Ok(ClipRects::default());
    }
    let Some(form) = cliprect_form(rule) else { return Err(super::drawstate::refusal::CLIPRECT_RULE) };
    if ctx(regs, WINDOW_OFFSET) != 0 {
        return Err(refusal::CLIPRECT_WINDOW_OFFSET);
    }
    let set_of = |set: u8| (0..4u32).filter(move |n| set & (1 << n) != 0);
    match form {
        ClipForm::PassAll => Ok(ClipRects::default()),
        ClipForm::PassNone => Ok(ClipRects { scissor: Some([0, 0, 0, 0]), discard: None }),
        ClipForm::InsideAll(set) => {
            let mut r = [i32::MIN, i32::MIN, i32::MAX, i32::MAX];
            for n in set_of(set) {
                let q = rectangle(regs, n)?;
                r = [r[0].max(q[0]), r[1].max(q[1]), r[2].min(q[2]), r[3].min(q[3])];
            }
            Ok(ClipRects { scissor: Some(r), discard: None })
        }
        ClipForm::InsideAny(set) | ClipForm::InsideNone(set) => {
            let mut rects = [vk::Rect2D::default(); 4];
            let mut count = 0;
            for n in set_of(set) {
                let [x0, y0, x1, y1] = rectangle(regs, n)?;
                // (A rectangle whose far edge is not past its near edge contains no pixel: an empty rectangle.)
                rects[count] = if x1 > x0 && y1 > y0 {
                    vk::Rect2D { offset: vk::Offset2D { x: x0, y: y0 }, extent: vk::Extent2D { width: (x1 - x0) as u32, height: (y1 - y0) as u32 } }
                } else {
                    vk::Rect2D::default()
                };
                count += 1;
            }
            Ok(ClipRects { scissor: None, discard: Some(DiscardRects { exclusive: matches!(form, ClipForm::InsideNone(_)), count: count as u8, rects }) })
        }
    }
}

/// A scissor with the clip rectangles' intersection applied (`ClipRects::scissor`); the rectangle itself when there is none.
pub fn clip_scissor(scissor: vk::Rect2D, clip: Option<[i32; 4]>) -> vk::Rect2D {
    let Some([cx0, cy0, cx1, cy1]) = clip else { return scissor };
    let x0 = scissor.offset.x.max(cx0);
    let y0 = scissor.offset.y.max(cy0);
    let x1 = (i64::from(scissor.offset.x) + i64::from(scissor.extent.width)).min(i64::from(cx1));
    let y1 = (i64::from(scissor.offset.y) + i64::from(scissor.extent.height)).min(i64::from(cy1));
    vk::Rect2D {
        offset: vk::Offset2D { x: x0, y: y0 },
        extent: vk::Extent2D { width: (x1 - i64::from(x0)).max(0) as u32, height: (y1 - i64::from(y0)).max(0) as u32 },
    }
}

/// PA_SC_MODE_CNTL_0 (0x28A48), PA_SC_LINE_STIPPLE (0x28A0C), PA_SU_LINE_STIPPLE_CNTL (0x28824) and PA_SU_LINE_STIPPLE_SCALE (0x28828).
const MODE_CNTL_0: u32 = 0x28A48;
const LINE_STIPPLE: u32 = 0x28A0C;
const SU_LINE_STIPPLE_CNTL: u32 = 0x28824;
const SU_LINE_STIPPLE_SCALE: u32 = 0x28828;

/// The line stipple of a draw (`pastate::line_stipple`): `None` for a draw that rasterizes no line segments or has the stipple off (nothing else is read).
///
/// RADV writes the Vulkan stipple as PA_SC_MODE_CNTL_0.LINE_STIPPLE_ENABLE (bit 2) = stippledLineEnable and PA_SC_LINE_STIPPLE = LINE_PATTERN (bits 0..15)
/// the 16-bit pattern, REPEAT_COUNT (16..23) = lineStippleFactor - 1, AUTO_RESET_CNTL (29..30) 1 for a line list and 2 for any other topology
/// (`radv_emit_raster_state`, a gfx10 or later chip), and writes nothing in PATTERN_BIT_ORDER (28) or the other bits. So (factor = REPEAT_COUNT + 1, the
/// pattern) with those two reset modes of a line list and a line strip are Vulkan's stipple; any other reset mode, the other bit order, a set reserved
/// bit, a nonzero PA_SU_LINE_STIPPLE_CNTL or _SCALE (registers RADV never writes), and the polygon edges of the line polygon mode (the Vulkan stipple text is
/// about line segments) are `line_stipple_unsourced`. Cost: two bit tests per draw; a dozen more for a stippled one.
pub fn line_stipple(regs: &Regs, topology: vk::PrimitiveTopology, polygon: vk::PolygonMode) -> Result<Option<LineStipple>, &'static str> {
    let list = topology == vk::PrimitiveTopology::LINE_LIST;
    let strip = topology == vk::PrimitiveTopology::LINE_STRIP;
    if !(list || strip || polygon == vk::PolygonMode::LINE) || ctx(regs, MODE_CNTL_0) & 4 == 0 {
        return Ok(None);
    }
    let word = proven(regs, LINE_STIPPLE, "register_unwritten:PA_SC_LINE_STIPPLE")?;
    let reset = (word >> 29) & 3;
    let known = (list && reset == 1) || (strip && reset == 2);
    // Reserved: bits 24..27 and 31 (`gfx103.json` PA_SC_LINE_STIPPLE has fields at 0..15, 16..23, 28 and 29..30 only).
    if !known || word & 0x8F00_0000 != 0 || word & (1 << 28) != 0 || proven(regs, SU_LINE_STIPPLE_CNTL, "register_unwritten:PA_SU_LINE_STIPPLE_CNTL")? != 0
        || proven(regs, SU_LINE_STIPPLE_SCALE, "register_unwritten:PA_SU_LINE_STIPPLE_SCALE")? != 0
    {
        return Err(refusal::LINE_STIPPLE_UNSOURCED);
    }
    Ok(Some(LineStipple { factor: ((word >> 16) & 0xFF) + 1, pattern: (word & 0xFFFF) as u16 }))
}

/// PA_SC_CONSERVATIVE_RASTERIZATION_CNTL (0x28C4C), DB_EQAA (0x28804) and PA_SC_AA_CONFIG (0x28BE0).
const CONSERVATIVE: u32 = 0x28C4C;
const DB_EQAA: u32 = 0x28804;
const AA_CONFIG: u32 = 0x28BE0;

/// What RADV writes for Vulkan's overestimate mode on a gfx10.3 chip (`radv_emit_msaa_state`, a pixel stage that does not read the fully covered
/// input): PREZ_AA_MASK_ENABLE, POSTZ_AA_MASK_ENABLE, CENTROID_SAMPLE_OVERRIDE (bits 22..24), OVER_RAST_ENABLE (0), UNDER_RAST_SAMPLE_SELECT = 1 (bit 6),
/// PBB_UNCERTAINTY_REGION_ENABLE (10) and ZMM_TRI_EXTENT (11); for the underestimate mode the three overrides, OVER_RAST_SAMPLE_SELECT = 1 (bit 1) and
/// UNDER_RAST_ENABLE (5). Each with DB_EQAA.OVERRASTERIZATION_AMOUNT 4 (bits 24..26) and PA_SC_AA_CONFIG.AA_MASK_CENTROID_DTMN 1 (bit 4), which the same
/// function writes with them.
pub const OVER_WORD: u32 = 1 | 1 << 6 | 1 << 10 | 1 << 11 | 7 << 22;
pub const UNDER_WORD: u32 = 1 << 1 | 1 << 5 | 7 << 22;

/// The conservative rasterization mode of a draw (VK_EXT_conservative_rasterization): the off form (neither enable set, none of the three overrides, the
/// coverage mask enable clear; NULL_SQUAD_AA_MASK_ENABLE either value: RADV writes 1 for its off form, the console's clear state 0, and the field is
/// no more than the null primitive's mask) is `Off`; exactly RADV's overestimate word and underestimate word (with the two companion fields) are `Over`
/// and `Under`; any other word with an enable or an override set is `conservative_word_unsourced`. Cost: one bit test for the off form.
pub fn conservative(regs: &Regs) -> Result<Conservative, &'static str> {
    let word = ctx(regs, CONSERVATIVE);
    let on = word & (1 | 1 << 5) != 0;
    if !on {
        return if word & (1 << 21 | 7 << 22) == 0 { Ok(Conservative::Off) } else { Err(refusal::CONSERVATIVE_WORD) };
    }
    // The companion fields RADV writes with the mode.
    if (ctx(regs, DB_EQAA) >> 24) & 7 != 4 || ctx(regs, AA_CONFIG) & (1 << 4) == 0 {
        return Err(refusal::CONSERVATIVE_WORD);
    }
    // The fields no word of RADV sets are compared as well: the words are exact (bits of the other fields are the register's own and RADV writes zeros).
    match word & !(1 << 13 | 1 << 14) {
        w if w == OVER_WORD => Ok(Conservative::Over),
        w if w == UNDER_WORD => Ok(Conservative::Under),
        _ => Err(refusal::CONSERVATIVE_WORD),
    }
}

/// The draw's three covpa states (`cliprect`, `line_stipple`, `conservative`) and the scissor intersection (`ClipRects::scissor`).
pub struct PaDecision {
    pub emit: PaEmit,
    pub scissor: Option<[i32; 4]>,
}

/// All three and the covpa2r rules (`para_bias`, `scheduling`), the first refusal by name. `topology`, `polygon` and `depth` (a depth plane is bound) are the draw's.
pub fn decide(regs: &Regs, topology: vk::PrimitiveTopology, polygon: vk::PolygonMode, depth: bool) -> Result<PaDecision, &'static str> {
    let clip = cliprect(regs)?;
    let stipple = line_stipple(regs, topology, polygon)?;
    let conservative = conservative(regs)?;
    para_bias(regs, topology, depth)?;
    scheduling(regs)?;
    Ok(PaDecision { emit: PaEmit { discard: clip.discard, stipple, conservative }, scissor: clip.scissor })
}
