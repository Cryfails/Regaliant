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
pub(in crate::gpu) use rdna::translate::psout::{AaMasks, LineBias};
pub(in crate::gpu) use crate::gpu::native_pass::direct::part::Degenerate;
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
    /// A line or point depth offset (a form that writes `FragDepth`) for a program the game orders early against its stores (DEPTH_BEFORE_SHADER, or an
    /// early Z_ORDER with EXEC_ON_HIER_FAIL clear): Vulkan applies a written depth after the early tests, which would test the unbiased depth.
    pub const DEPTH_BIAS_EARLY_TESTS: &str = "depth_bias_line_point_early_tests";
    /// PA_SC_BINNER_CNTL_0.BIN_MAPPING_MODE (bits 30:29) of 3: the register database (`gfx103.json`) names 0 NONE, 1 RTA_INDEX and 2 POPS only.
    pub const BINNER_MAPPING_UNDEFINED: &str = "binner_mapping_undefined";
}

const SU_SC_MODE_CNTL: u32 = 0x28814;
const MODE_CNTL_1: u32 = 0x28A4C;
const AA_MASK_0: u32 = 0x28C38;
const AA_MASK_1: u32 = 0x28C3C;
const BINNER_CNTL_0: u32 = 0x28C44;
/// PA_SU_POLY_OFFSET_FRONT_SCALE, _FRONT_OFFSET, _BACK_SCALE, _BACK_OFFSET: the four polygon offset words (the clamp, 0x28B7C, is no offset by itself).
const POLY_OFFSET_WORDS: [u32; 4] = [0x28B80, 0x28B84, 0x28B88, 0x28B8C];

/// PA_SU_POLY_OFFSET_DB_FMT_CNTL (0x28B78) and PA_SU_POLY_OFFSET_CLAMP (0x28B7C).
const POLY_OFFSET_FMT: u32 = 0x28B78;
const POLY_OFFSET_CLAMP: u32 = 0x28B7C;

/// POLY_OFFSET_PARA_ENABLE (PA_SU_SC_MODE_CNTL bit 13, best evidence: the field's name, the offset of parallel lines and points; radeonsi sets it with
/// the offset of the point and line polygon modes): the depth offset of the draw's line and point primitives. Inert unless the draw rasterizes line or
/// point primitives (a line or point topology; every polygon mode of a triangle topology takes Vulkan's polygon bias, RADV `radv_emit_raster_state` writes
/// the front and back enables from `depthBiasEnable` for every mode), has a depth plane to bias, and has a nonzero offset or scale word.
/// Then the offset is `LineBias` in the pixel form (`rdna::translate::psout`): Vulkan's depth bias is a polygon's (primsrast, Depth Bias), so a
/// line or point gets none from the draw state. The words are the front pair, even where the back pair differs (a primitive with no face: Vulkan, interfaces, built-in `FrontFacing`, is non-zero for a fragment of a non-polygon primitive, so
/// a point or a line is front facing; RADV writes the same pair to both faces, `radv_cmd_buffer.c` S_028814 POLY_OFFSET_FRONT_ENABLE and BACK_ENABLE
/// from the one `depth_bias.enable`; best evidence, named in the report), the scale as the factor (RADV writes the slope factor times 16, `radv_emit_depth_bias_state`), the clamp word, and the
/// unit PA_SU_POLY_OFFSET_DB_FMT_CNTL names (NEG_NUM_DB_BITS bits 0..7, DB_IS_FLOAT_FMT bit 8; bits above are `depth_bias_format_reserved_bits`).
/// Cost: one bit test; the topology compare and up to eight loads only with the bit set.
pub fn para_bias(regs: &Regs, topology: vk::PrimitiveTopology, depth: bool) -> Result<Option<LineBias>, &'static str> {
    if ctx(regs, SU_SC_MODE_CNTL) & (1 << 13) == 0 || !depth {
        return Ok(None);
    }
    use vk::PrimitiveTopology as T;
    let line_or_point = matches!(topology, T::POINT_LIST | T::LINE_LIST | T::LINE_STRIP | T::LINE_LIST_WITH_ADJACENCY | T::LINE_STRIP_WITH_ADJACENCY);
    if !line_or_point {
        return Ok(None);
    }
    // The back pair (POLY_OFFSET_WORDS[2..]) is the polygons' back faces': a point or line is front facing and never takes it.
    let [front_scale, front_offset] = [POLY_OFFSET_WORDS[0], POLY_OFFSET_WORDS[1]].map(|a| ctx(regs, a));
    if front_scale == 0 && front_offset == 0 {
        return Ok(None);
    }
    // A line or a point has no face and the front and back words may differ: the front pair is the one a faceless primitive takes (the rule below).
    let fmt = ctx(regs, POLY_OFFSET_FMT);
    if fmt >> 9 != 0 {
        return Err(super::drawstate::refusal::DEPTH_BIAS_FORMAT);
    }
    if f32::from_bits(front_scale) == 0.0 && f32::from_bits(front_offset) == 0.0 {
        return Ok(None);
    }
    Ok(Some(LineBias {
        offset: front_offset,
        scale: (f32::from_bits(front_scale) / 16.0).to_bits(),
        clamp: ctx(regs, POLY_OFFSET_CLAMP),
        neg: (fmt & 0xFF) as u8 as i8,
        float_fmt: fmt >> 8 & 1 != 0,
    }))
}

/// The depth offset `bias` (`para_bias`) a program takes, from its DB_SHADER_CONTROL word `shader`: a program that exports depth itself (Z_EXPORT_ENABLE, bit 0)
/// has its own depth replace the offset one (the hardware offsets the interpolated depth, which the export then replaces), so it needs no form; a program the game
/// orders early against its stores (`targets::ps_order` `ByGame`, `EarlyAndLate`, `EarlyOnly`) is `depth_bias_line_point_early_tests`, because Vulkan applies a
/// written depth after the early tests (fragops, Depth Replacement: it replaces the depth "after the fragment shader") and the early test would see the unbiased
/// one; a program that writes no memory (no order to see), runs late, or falls back to late takes the form. Cost: a few bit tests.
pub fn bias_for_program(bias: Option<LineBias>, shader: u32, writes_memory: bool, early_and_late: bool) -> Result<Option<LineBias>, &'static str> {
    use super::targets::PsOrder;
    let Some(b) = bias else { return Ok(None) };
    if shader & 1 != 0 {
        return Ok(None);
    }
    match super::targets::ps_order(shader, writes_memory, early_and_late) {
        PsOrder::Unseen | PsOrder::Late | PsOrder::LateFallback => Ok(Some(b)),
        PsOrder::ByGame | PsOrder::EarlyAndLate | PsOrder::EarlyOnly => Err(refusal::DEPTH_BIAS_EARLY_TESTS),
    }
}

/// The per-pixel AA masks (PA_SC_AA_MASK_X0Y0_X1Y0 at 0x28C38 and PA_SC_AA_MASK_X0Y1_X1Y1 at 0x28C3C: the masks of the pixels X0Y0, X1Y0, X0Y1 and X1Y1
/// of a quad, 16 bits each) of a draw of `samples` samples, as the pixel stage's form needs them (`AaMasks`), or None when the stored form serves:
/// * masks that differ in a sample bit between the pixels of a quad: Vulkan's sample mask is one mask for all pixels (`drawstate::sample_mask_of` then
///   takes all ones), so the form writes the `SampleMask` output of the pixel's quad position (`out`; Vulkan, interfaces, SampleMask: "Values written to the
///   SampleMask built-in in the Output storage class will be used by the multisample coverage operation");
/// * COVERAGE_AA_MASK_ENABLE (PA_SC_CONSERVATIVE_RASTERIZATION_CNTL bit 21, AMD's PAL writes it for the overestimate mode: the AA mask applies to the
///   coverage the pixel stage sees; Vulkan's `SampleMask` input is the coverage "calculated by fragment operations that executed prior to fragment
///   shading", before the sample mask test, so the mask is not in it) with masks that are not all ones in the draw's sample bits, for a program that
///   reads the covered-samples input (`reads_coverage`): the form ANDs the input with the mask (`cover`).
/// Bits above the sample count select no sample and are dropped from the key. Cost: four compares per draw; nothing else for the full mask.
pub fn aa_masks(regs: &Regs, samples: u32, reads_coverage: bool) -> Option<AaMasks> {
    let (w0, w1) = (ctx(regs, AA_MASK_0), ctx(regs, AA_MASK_1));
    let keep = if samples >= 16 { 0xFFFF } else { (1u32 << samples) - 1 };
    let masks = [(w0 & 0xFFFF) & keep, (w0 >> 16) & keep, (w1 & 0xFFFF) & keep, (w1 >> 16) & keep];
    let out = masks.iter().any(|&m| m != masks[0]);
    let cover = ctx(regs, CONSERVATIVE) & (1 << 21) != 0 && reads_coverage && masks.iter().any(|&m| m != keep);
    (out || cover).then_some(AaMasks { masks: masks.map(|m| m as u16), out, cover })
}

/// Whether the draw's AA masks differ between the pixels of a quad in a sample bit (the draw needs the form's `SampleMask` output).
pub fn aa_masks_differ(regs: &Regs, samples: u32) -> bool {
    aa_masks(regs, samples, false).is_some_and(|a| a.out)
}

/// KILL_PIX_POST_HI_Z (PA_SC_MODE_CNTL_1 bit 14) with DB_SHADER_CONTROL.EXEC_ON_HIER_FAIL (bit 9): the pixel program runs where the hierarchical Z test
/// fails and the pixels it ran for are then killed ("kill pixels after the hierarchical Z test", the register database's field name; RADV sets
/// EXEC_ON_HIER_FAIL for a program that writes memory, `radv_shader_graphics.c`, so the program's stores happen for pixels the hierarchical test rejects).
/// That is Vulkan's order for a program that writes storage resources and declares no early test: "A fragment shader must not be executed if a fragment
/// operation that executes before fragment shading discards the fragment", and the depth test is a fragment operation that follows shading (fragops), so
/// the program runs for every fragment and the tests, which kill the pixels, follow it: `targets::ps_order` is `Late` whenever EXEC_ON_HIER_FAIL is set (for
/// a program that writes memory; one that writes none shows no order). So the pair of bits is the late order the draw already has, and no refusal remains for it. The bit
/// alone, or with EXEC_ON_HIER_FAIL clear, changes no pixel either (a pixel the hierarchical test rejects is rejected again by the exact test, whichever
/// pixels the hierarchical stage is told to kill). BIN_MAPPING_MODE (PA_SC_BINNER_CNTL_0 bits 30:29) is scheduling for 0, 1 and 2 (Vulkan's rasterization
/// order and fragment shader interlock hold without it: RADV never writes the field) and undefined for 3. Cost: one load and one bit test.
pub fn scheduling(regs: &Regs) -> Result<(), &'static str> {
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
/// and `Under`; any other word with an enable or an override set is `conservative_word_unsourced`. COVERAGE_AA_MASK_ENABLE (bit 21) is none of the mode's
/// words: AMD's PAL writes it 1 with the overestimate mode and 0 with the underestimate and RADV leaves it 0, and it only decides whether the AA mask is in the
/// coverage the pixel stage reads (`aa_masks`), so every mode takes either value of it. Cost: one bit test for the off form.
pub fn conservative(regs: &Regs) -> Result<Conservative, &'static str> {
    let word = ctx(regs, CONSERVATIVE);
    let on = word & (1 | 1 << 5) != 0;
    if !on {
        return if word & (7 << 22) == 0 { Ok(Conservative::Off) } else { Err(refusal::CONSERVATIVE_WORD) };
    }
    // The companion fields RADV writes with the mode.
    if (ctx(regs, DB_EQAA) >> 24) & 7 != 4 || ctx(regs, AA_CONFIG) & (1 << 4) == 0 {
        return Err(refusal::CONSERVATIVE_WORD);
    }
    // The fields no word of RADV sets are compared as well: the words are exact (bits of the other fields are the register's own and RADV writes zeros).
    match word & !(1 << 13 | 1 << 14 | 1 << 21) {
        w if w == OVER_WORD => Ok(Conservative::Over),
        w if w == UNDER_WORD => Ok(Conservative::Under),
        _ => Err(refusal::CONSERVATIVE_WORD),
    }
}

/// The draw's three covpa states (`cliprect`, `line_stipple`, `conservative`) and the scissor intersection (`ClipRects::scissor`).
pub struct PaDecision {
    pub emit: PaEmit,
    pub scissor: Option<[i32; 4]>,
    /// The depth offset of a line or point draw (`para_bias`): the pixel form's, once the program is known (`draw::second_form`).
    pub bias: Option<LineBias>,
}

/// All three and the covpa2r rules (`para_bias`, `scheduling`), the first refusal by name. `topology`, `polygon` and `depth` (a depth plane is bound) are the draw's.
pub fn decide(regs: &Regs, topology: vk::PrimitiveTopology, polygon: vk::PolygonMode, depth: bool) -> Result<PaDecision, &'static str> {
    let clip = cliprect(regs)?;
    let stipple = line_stipple(regs, topology, polygon)?;
    let conservative = conservative(regs)?;
    let bias = para_bias(regs, topology, depth)?;
    scheduling(regs)?;
    Ok(PaDecision { emit: PaEmit { discard: clip.discard, stipple, conservative, form: PaForm::default(), degenerate: Degenerate::None }, scissor: clip.scissor, bias })
}

// ---------------------------------------------------------------------------------------------
// The second pass (`covpa2v`): window offset, the transform enables, the pixel centre, degenerate scales, the depth clamp range, the guard
// band and the clip bits that need a note. Every function is pure and a handful of bit and f32 operations; the sealed predicates of
// `drawstate` (`admit_viewport`, `admit_clip_volume`, `admit_assembly`, `admit_raster_registers_ms`) keep every branch and are handed the
// state left after these rules took their part, so the draw path and the survey (`draw/survey.rs`) both ask these functions.
// ---------------------------------------------------------------------------------------------

/// Census names of this pass (a drawn draw whose state has a result the Vulkan state does not carry exactly, or a state that does nothing).
pub mod note {
    /// A viewport transform word of x or y that is not a finite number: no window coordinate of x or y is a number, so no sample is covered. Best
    /// evidence (no source gives the rasterizer's result for a non-finite window position): the draw rasterizes nothing (`rasterizerDiscardEnable`).
    pub const VIEWPORT_NOT_FINITE: &str = "viewport_xy_not_finite_draws_nothing";
    /// An x or y viewport scale of zero with triangles in the fill polygon mode and no conservative overestimate: every vertex of a primitive has the same
    /// window x (or y), so every triangle has zero area and covers no sample: the draw rasterizes nothing.
    pub const VIEWPORT_SCALE_ZERO: &str = "viewport_scale_zero_draws_nothing";
    /// PA_CL_CLIP_CNTL.DIS_CLIP_ERR_DETECT (bit 20) set: an error detection of the clipper, no effect on the picture (the brief's inert class).
    pub const CLIP_ERROR_DETECT: &str = "clip_error_detect_disabled";
    /// PA_CL_CLIP_CNTL.CLIP_DISABLE (bit 16) set: the clipper is off. The depth clip is off (`depthClipEnable`), the depth clamped, the x and y planes are
    /// the viewport's. A vertex with w <= 0 has no defined picture: named, not proved.
    pub const CLIP_DISABLED_W: &str = "clip_disabled_w_unchecked";
    /// PA_CL_CLIP_CNTL.VTE_VPORT_PROVOKE_DISABLE (bit 25) set on a vertex stage that writes the viewport index: drawn with Vulkan's rule, the provoking
    /// vertex's index for the primitive (exact when the vertices of a primitive agree; by the field's name).
    pub const VTE_VIEWPORT_PER_VERTEX: &str = "vte_viewport_per_vertex";
    /// PA_CL_CLIP_CNTL.DX_LINEAR_ATTR_CLIP_ENA clear with a linear (noperspective) pixel input: Vulkan's clipping adjusts the parameter of a noperspective
    /// output to vary linearly in framebuffer space (the same as the bit set); a vertex the clipper makes takes that value: identical on every primitive no
    /// plane clips.
    pub const LINEAR_ATTR_CLIP_SPACE: &str = "linear_attr_clip_space_t";
    /// A guard band factor that is not a number.
    pub const GUARD_BAND_NAN: &str = "guard_band_not_a_number";
    /// A discard band (PA_CL_GB_*_DISC_ADJ) inside the clip band or the viewport: whole primitives are discarded by a window rectangle, which Vulkan has no state for.
    pub const GUARD_BAND_DISCARD: &str = "guard_band_discard_inside_clip";
    /// A clip band below the viewport on a multisampled draw: a scissor is per pixel, the band per sample.
    pub const GUARD_BAND_MULTISAMPLE: &str = "guard_band_below_one_multisample";
    /// A viewport depth range outside [0, 1] on a fixed-point depth attachment with DB_RENDER_OVERRIDE.DISABLE_VIEWPORT_CLAMP: no clamp keeps the depth
    /// in the format's range, and no driver shows the unclamped conversion.
    pub const DEPTH_UNCLAMPED_FIXED: &str = "viewport_depth_unclamped_fixed_point";
}

const VTE_CNTL: u32 = 0x28818;
const MODE_CNTL: u32 = 0x28814;
const PIX_CENTER: u32 = 0x28BE4;

/// The window offset, PA_SC_WINDOW_OFFSET (X in bits 0..15, Y in bits 16..31; two 16-bit fields in `gfx103.json`, taken as signed: a window may lie left of
/// or above the screen origin, best evidence (G391) as no enumeration is given). The offset from window to screen coordinates.
pub fn window_offset(regs: &Regs) -> (i32, i32) {
    let word = ctx(regs, WINDOW_OFFSET);
    (i32::from(word as u16 as i16), i32::from((word >> 16) as u16 as i16))
}

/// The vertex positions' share of the window offset (PA_SU_SC_MODE_CNTL.VTX_WINDOW_OFFSET_ENABLE, bit 16): the offset itself, else none.
pub fn vertex_offset(regs: &Regs) -> (i32, i32) {
    if ctx(regs, MODE_CNTL) & (1 << 16) != 0 { window_offset(regs) } else { (0, 0) }
}

/// `part::scissor_of` with the window offset: the window scissor, the generic scissor and the viewport scissor whose TL word has WINDOW_OFFSET_DISABLE
/// (bit 31) clear are moved by the offset before the intersection (the register database, `gfx103.json` PA_SC_WINDOW_SCISSOR_TL; RADV writes the bit set
/// on every viewport scissor, `radv_emit_viewport`, the reading that the bit is the rectangle's opt-out); the screen scissor (screen coordinates) never.
/// The result is clipped to the render area (no pixel exists outside it). With a zero offset it is `scissor_of`, word for word. Cost: `scissor_of`'s.
pub fn window_scissor(rects: [(u32, u32); 4], vport: bool, area: (u32, u32), offset: (i32, i32)) -> (i32, i32, i32, i32) {
    let mut s = (0i32, 0i32, area.0 as i32, area.1 as i32);
    let bits = [0xFFFF, 0x7FFF, 0x7FFF, 0x7FFF];
    for (i, &(a, b)) in rects.iter().enumerate() {
        if i == 3 && !vport {
            continue;
        }
        let bits = bits[i];
        let (dx, dy) = if i > 0 && a >> 31 == 0 { offset } else { (0, 0) };
        let (x0, y0) = ((a & bits) as i32 + dx, ((a >> 16) & bits) as i32 + dy);
        let (x1, y1) = ((b & bits) as i32 + dx, ((b >> 16) & bits) as i32 + dy);
        if x1 > x0 && y1 > y0 {
            s = (s.0.max(x0), s.1.max(y0), s.2.min(x1), s.3.min(y1));
        }
    }
    s
}

/// The viewport transform words and enable bits as one Vulkan viewport: per axis the console computes window = n * S + O with S the scale when its
/// enable (PA_CL_VTE_CNTL VPORT_*_SCALE_ENA, bits 0, 2, 4) is set and 1 else, and O the offset when its enable (bits 1, 3, 5) is set and 0 else
/// (`gfx103.json` field names; radeonsi clears the six only for window-space positions, `si_state_shaders.cpp`). That is another transform of the same
/// kind, so the disabled words are replaced (1 and 0) and all six enables are reported set: exact, CPU only. The vertex formats (VTX_XY_FMT bit 8 and
/// VTX_Z_FMT bit 9: positions that are window coordinates already) are not this rule's: the word is returned as it is, so `viewport` refuses it as before.
/// The words are in register order XSCALE, XOFFSET, YSCALE, YOFFSET, ZSCALE, ZOFFSET. Cost: six bit tests.
pub fn vte_words(vte: u32, mut words: [u32; 6]) -> (u32, [u32; 6]) {
    if vte & 0x300 != 0 || vte & 0x3F == 0x3F {
        return (vte, words);
    }
    for (k, w) in words.iter_mut().enumerate() {
        if vte & (1 << k) == 0 {
            *w = (if k % 2 == 0 { 1.0f32 } else { 0.0 }).to_bits();
        }
    }
    (vte | 0x3F, words)
}

/// Whether the draw is triangles in the fill polygon mode with no conservative overestimate: the only draws whose primitives have no area when a window
/// coordinate is the same at every vertex. From the registers (the primitive type 4, 5, 6 of VGT_PRIMITIVE_TYPE, PA_SU_SC_MODE_CNTL's polygon mode, the
/// conservative word).
pub fn plain_triangles(regs: &Regs) -> bool {
    let prim = regs.get(super::regs::Space::Uc, 0x242) & 0x3F;
    matches!(prim, 4..=6)
        && super::drawstate::polygon_mode(ctx(regs, MODE_CNTL), false) == Ok(vk::PolygonMode::FILL)
        && matches!(conservative(regs), Ok(Conservative::Off))
}

/// What a viewport's transform words become for the sealed `viewport` predicate, and what is added to the Vulkan viewport afterwards.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Geometry {
    /// The transform enables and words to hand `drawstate::admit_viewport`.
    pub vte: u32,
    pub words: [u32; 6],
    /// The census name of a draw that rasterizes nothing (`rasterizerDiscardEnable`), with the viewport made the render area.
    pub discard: Option<&'static str>,
    /// Added to the Vulkan viewport's x and y: the half pixel of PA_SU_VTX_CNTL.PIX_CENTER clear (D3D's centres at integers: the geometry moves half a
    /// pixel for Vulkan's centres at +0.5; Gallium `p_state.h` `half_pixel_center`, radeonsi `S_028BE4_PIX_CENTER(half_pixel_center)`) and the vertex
    /// window offset.
    pub shift: (f32, f32),
    /// A viewport the Vulkan viewport cannot hold (a window-space position format, VTX_W0_FMT clear, a mirrored x, a zero scale of a primitive that has a length): the
    /// vertex form's position transform (`covpa2v2`) does the console's transform, and the Vulkan viewport is the render area (`words`, identity).
    pub xform: Option<Xform>,
}

/// `Geometry` of viewport `n` of a draw on a render `area`. `plain` asks `plain_triangles` (only a zero scale reads it). A non-finite x or y scale or offset, or a zero x or y scale of a plain triangle draw, leaves the draw
/// nothing to rasterize (`note::VIEWPORT_NOT_FINITE`, `note::VIEWPORT_SCALE_ZERO`): the viewport becomes the render
/// area so every other rule sees an ordinary viewport. A viewport the Vulkan viewport cannot hold (`needs_transform`) is the vertex form's (`xform`), with the
/// viewport the render area likewise. A zero scale with a conservative overestimate stays `viewport`'s refusal.
/// Cost: the six words, three loads and about thirty operations; no allocation.
pub fn geometry(regs: &Regs, n: u32, area: (u32, u32), plain: impl FnOnce() -> bool) -> Geometry {
    let vte_raw = ctx(regs, VTE_CNTL);
    let raw = super::drawstate::viewport_words(regs, n);
    let (vte, mut words) = vte_words(vte_raw, raw);
    let eff = effective_words(vte_raw, raw);
    let [xs, xo, ys, yo, ..] = eff.map(f32::from_bits);
    let mut discard = None;
    let mut xform = None;
    let zero = xs == 0.0 || ys == 0.0;
    let is_plain = zero && plain();
    if !(xs.is_finite() && xo.is_finite() && ys.is_finite() && yo.is_finite()) {
        discard = Some(note::VIEWPORT_NOT_FINITE);
    } else if zero && is_plain {
        discard = Some(note::VIEWPORT_SCALE_ZERO);
    } else if needs_transform(vte_raw, eff, is_plain, zero && matches!(conservative(regs), Ok(Conservative::Off | Conservative::Over))) {
        xform = Some(Xform { vte: vte_raw, words: eff });
    }
    let (w, h) = (area.0 as f32 / 2.0, area.1 as f32 / 2.0);
    if discard.is_some() {
        words[..4].copy_from_slice(&[w, w, h, h].map(f32::to_bits));
    }
    let mut vte = vte;
    if xform.is_some() {
        // The render area as a viewport of depth 0 to 1 (negativeOneToOne: scale and offset 0.5), every enable set.
        let (zs, zo) = if ctx(regs, 0x28810) & (1 << 19) == 0 { (0.5f32, 0.5f32) } else { (1.0, 0.0) };
        words = [w, w, h, h, zs, zo].map(f32::to_bits);
        vte = 0x3F;
    }
    let half = if ctx(regs, PIX_CENTER) & 1 == 0 { 0.5 } else { 0.0 };
    let (ox, oy) = vertex_offset(regs);
    Geometry { vte, words, discard, xform, shift: (half + ox as f32, half + oy as f32) }
}

/// The Vulkan viewport (x, y, width, height, min depth, max depth as f32 bits) with `shift` added to x and y; the words as they are for no shift.
pub fn shifted(v: [u32; 6], shift: (f32, f32)) -> [u32; 6] {
    if shift == (0.0, 0.0) {
        return v;
    }
    let mut v = v;
    v[0] = (f32::from_bits(v[0]) + shift.0).to_bits();
    v[1] = (f32::from_bits(v[1]) + shift.1).to_bits();
    v
}

/// PA_CL_CLIP_CNTL as the sealed `clip_volume` and `viewport_clamp` predicates read it: the boundary edge flag of a fill draw cleared (`clip_word`), and
/// CLIP_DISABLE (bit 16) turned into what it does in Vulkan: the clipper off is no depth clip and a depth clamp (both Z clip disables set, bits 26 and 27),
/// user planes and the programmable near plane doing nothing (UCP_ENA, bits 0..5, cleared). X and Y: Vulkan's clip removes only what lies outside the
/// viewport rectangle (`scissor_wider_than_viewport` names the rest), `note::CLIP_DISABLED_W` the vertices with w <= 0. Source: radeonsi sets CLIP_DISABLE
/// with window-space positions only, whose Gallium meaning is no clipping (`si_emit_clip_regs`, `S_028810_CLIP_DISABLE(window_space)`). Cost: two bit tests.
pub fn clip_normal(clip: u32, fill: bool) -> u32 {
    let clip = clip_word(clip, fill);
    if clip & (1 << 16) == 0 { clip } else { (clip & !(1 << 16 | 0x3F)) | 3 << 26 }
}

/// The depth clamp range words (PA_SC_VPORT_ZMIN_n, ZMAX_n, f32 bits) as the clamp is: the hardware clamps depth to [min, max] (RADV writes `MIN2` then `MAX2`
/// of the range, `radv_get_viewport_zmin_zmax`), so a reversed pair is taken ordered (best evidence, named); a NaN bound clamps nothing on its side
/// (IEEE 754-2008 `minNum`/`maxNum`, the rule the RDNA2 ISA names for float min and max), replaced by the attachment's own limit (0 or 1 for a fixed-point
/// attachment, -MAX or MAX for a float one); on a fixed-point attachment the range is cut to [0, 1] (the stored value cannot leave it). Cost: a few compares.
pub fn clamp_words(zmin: u32, zmax: u32, fixed_point: bool) -> [u32; 2] {
    let (lo_limit, hi_limit) = if fixed_point { (0.0, 1.0) } else { (-f32::MAX, f32::MAX) };
    let (a, b) = (f32::from_bits(zmin), f32::from_bits(zmax));
    let a = if a.is_nan() { lo_limit } else { a };
    let b = if b.is_nan() { hi_limit } else { b };
    let (mut lo, mut hi) = (a.min(b), a.max(b));
    if fixed_point {
        (lo, hi) = (lo.clamp(0.0, 1.0), hi.clamp(0.0, 1.0));
    }
    [lo.to_bits(), hi.to_bits()]
}

/// Whether a Vulkan viewport's depth range (min, max as f32 bits) lies outside [0, 1] (Vulkan needs VK_EXT_depth_range_unrestricted for it).
pub fn depth_outside_unit(depth: [u32; 2]) -> bool {
    depth.iter().any(|&b| !(0.0..=1.0).contains(&f32::from_bits(b)))
}

/// A viewport depth range outside [0, 1] on a fixed-point depth attachment (`fixed_point`): the console clamps depth to the clamp range (ZMIN..ZMAX, cut
/// to the format's [0, 1]) then stores it in the format, so the PC form is Vulkan's depth clamp to that range with the depth clip the clip bits give
/// (VK_EXT_depth_range_unrestricted for the viewport, VK_EXT_depth_clamp_control for the range, VK_EXT_depth_clip_enable for the clip with a clamp; each a
/// device offer that `State::validate` names). Returns the clamp range (cut to [0, 1], f32 bits) the draw takes; refused as `note::DEPTH_UNCLAMPED_FIXED`
/// with DB_RENDER_OVERRIDE.DISABLE_VIEWPORT_CLAMP (bit 16): no source shows the unclamped conversion. `None` when the rule does not apply.
pub fn fixed_point_range(render_override: u32, zmin: u32, zmax: u32, depth: [u32; 2], fixed_point: bool) -> Result<Option<[u32; 2]>, &'static str> {
    if !fixed_point || !depth_outside_unit(depth) {
        return Ok(None);
    }
    if render_override & (1 << 16) != 0 {
        return Err(note::DEPTH_UNCLAMPED_FIXED);
    }
    Ok(Some(clamp_words(zmin, zmax, true)))
}

/// The clip bands of a draw (PA_CL_GB_{VERT,HORZ}_CLIP_ADJ factors below 1), x then y: `None` for a factor of at least 1 (the viewport's whole extent: no
/// geometry the viewport shows is cut). `Some(g)`: the clipper's planes are x = +-g w (and y), a window rectangle around the viewport's centre with half
/// size g |scale|; clipping a primitive to an axis-aligned window rectangle keeps the pixels a scissor of that rectangle keeps (`band_scissor`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Band {
    pub x: Option<f32>,
    pub y: Option<f32>,
}

/// PA_CL_GB_VERT_CLIP_ADJ (0x28BE8), VERT_DISC_ADJ (0x28BEC), HORZ_CLIP_ADJ (0x28BF0), HORZ_DISC_ADJ (0x28BF4), f32.
const GB_VERT_CLIP: u32 = 0x28BE8;

/// The guard band of a draw (`multisample`: more than one sample). A clip factor of at least 1 (infinity included) is no band; one below 1 is a `Band` (a
/// negative one is refused as `drawstate::refusal::GUARD_BAND`: no window rectangle has a negative size); a discard factor below the smaller of its clip
/// factor and 1 discards whole primitives by a window rectangle (`note::GUARD_BAND_DISCARD`); a factor that is not a number is `note::GUARD_BAND_NAN`; a
/// band below 1 on a multisampled draw is `note::GUARD_BAND_MULTISAMPLE`. Cost: four loads and eight compares.
pub fn guard_band(regs: &Regs, multisample: bool) -> Result<Band, &'static str> {
    let [vc, vd, hc, hd] = [0u32, 4, 8, 12].map(|d| f32::from_bits(ctx(regs, GB_VERT_CLIP + d)));
    if [vc, vd, hc, hd].iter().any(|v| v.is_nan()) {
        return Err(note::GUARD_BAND_NAN);
    }
    if [vc, vd, hc, hd].iter().any(|&v| v < 0.0) {
        return Err(super::drawstate::refusal::GUARD_BAND);
    }
    if vd < vc.min(1.0) || hd < hc.min(1.0) {
        return Err(note::GUARD_BAND_DISCARD);
    }
    let below = |g: f32| (g < 1.0).then_some(g);
    let band = Band { x: below(hc), y: below(vc) };
    if multisample && (band.x.is_some() || band.y.is_some()) {
        return Err(note::GUARD_BAND_MULTISAMPLE);
    }
    Ok(band)
}

/// The scissor `(x0, y0, x1, y1)` intersected with the band rectangle of the Vulkan viewport `viewport` (x, y, width, height as f32 bits): the centre of the
/// viewport plus or minus g times half its size, in whole pixels by the pixel centres inside it: a centre exactly on the near edge is covered and one on the
/// far edge is not (the top-left rule of Vulkan's rasterization, for the edge the clipper makes; best evidence, named), so `ceil(edge - 0.5)` for both edges.
/// No band: the scissor as it is.
pub fn band_scissor(scissor: (i32, i32, i32, i32), viewport: [u32; 6], band: Band) -> (i32, i32, i32, i32) {
    let [x, y, w, h] = [viewport[0], viewport[1], viewport[2], viewport[3]].map(f32::from_bits);
    let edges = |origin: f32, size: f32, g: f32| {
        let (c, half) = (origin + size / 2.0, g * size.abs() / 2.0);
        (((c - half) - 0.5).ceil() as i32, ((c + half) - 0.5).ceil() as i32)
    };
    let (mut x0, mut y0, mut x1, mut y1) = scissor;
    if let Some(g) = band.x {
        let (lo, hi) = edges(x, w, g);
        (x0, x1) = (x0.max(lo), x1.min(hi));
    }
    if let Some(g) = band.y {
        let (lo, hi) = edges(y, h, g);
        (y0, y1) = (y0.max(lo), y1.min(hi));
    }
    (x0, y0, x1, y1)
}

/// The census names of the clip and rasterizer bits this pass reads for a draw (`clip` PA_CL_CLIP_CNTL, `spi_input` SPI_PS_INPUT_ENA, `vs_out`
/// PA_CL_VS_OUT_CNTL): pushed for a drawn draw. Cost: five bit tests.
pub fn clip_notes(clip: u32, spi_input: u32, vs_out: u32, notes: &mut Vec<&'static str>) {
    if clip & (1 << 20) != 0 {
        notes.push(note::CLIP_ERROR_DETECT);
    }
    if clip & (1 << 16) != 0 {
        notes.push(note::CLIP_DISABLED_W);
    }
    if clip & (1 << 25) != 0 && super::drawstate::vs_out_viewports(vs_out) {
        notes.push(note::VTE_VIEWPORT_PER_VERTEX);
    }
    if clip & (1 << 24) == 0 && linear_inputs(spi_input) {
        notes.push(note::LINEAR_ATTR_CLIP_SPACE);
    }
}

// ---------------------------------------------------------------------------------------------
// The second forms of the rasterizer state (`covpa2v2`): user clip planes, the programmable near plane, the position transform of the window-space
// formats, a mirrored x and the degenerate scales, and the linear interpolation. Vulkan fixes each in the shader (a `ClipDistance` or `CullDistance`
// output, a position rewrite, an interpolation decoration), so a draw that needs one asks for a second form of its program (`forms`); the per-draw
// values the form reads are the vertex form block (`vertex_block`), written into the stage's SGPR data.
// ---------------------------------------------------------------------------------------------

pub use rdna::translate::PaForm;
use rdna::translate::posexport::{Layout, Offer};

/// Refusal names of the second forms.
pub mod form_refusal {
    /// A vertex stage that writes a viewport index with the position transform when the viewports it can use do not all give the same transform: the PC way
    /// would be a table of sixteen transforms in the block, which is not built.
    /// Counted (covpa2v3): 0 of the game's 1275 distinct vertex programs write a viewport index (the programs' own PA_CL_VS_OUT_CNTL words: USE_VTX_VIEWPORT_INDX never set),
    /// and 0 draws of the saved frames, so no draw can reach it.
    pub const TRANSFORM_BY_VIEWPORT_INDEX: &str = "vertex_transform_by_viewport_index";
    /// PA_CL_PROG_NEAR_CLIP_Z is not a finite number: the near plane has no position.
    pub const PROG_NEAR_NOT_FINITE: &str = "prog_near_clip_z_not_finite";
    /// The device offers no `ClipDistance`: the user planes, the near plane of a form and the clip volume of the window-space formats are the vertex stage's clip distances.
    pub use rdna::translate::posexport::refusal::{DEVICE_CLIP, DEVICE_CULL, DEVICE_MAX_CLIP, DEVICE_MAX_COMBINED, DEVICE_MAX_CULL};
}

/// Census names of the second forms (a drawn draw whose state is served by a second form, with the rule that holds where the source is silent).
pub mod form_note {
    /// User clip planes with the stage's own clip distances: both clip (best evidence, G391: each PA_CL_VS_OUT_CNTL.CLIP_DIST_ENA_n and PA_CL_CLIP_CNTL.UCP_ENA_n names its own plane in the
    /// register database `gfx103.json`, and no field makes one replace the other).
    pub const UCP_WITH_OWN_CLIP: &str = "ucp_with_vertex_clip_distance";
    /// User clip planes on a draw that rasterizes points: PA_CL_CLIP_CNTL.PS_UCP_MODE and PS_UCP_Y_SCALE_NEG name a per-pixel point-sprite plane rule that no local source defines; the
    /// vertex rule is Vulkan's point rule (clipping.adoc: a point outside the clip volume is discarded), best evidence.
    pub const UCP_POINT_RULE: &str = "ucp_point_vertex_rule";
    /// ZCLIP_PROG_NEAR_ENA with the near plane on: the near plane is the plane of constant clip depth PA_CL_PROG_NEAR_CLIP_Z (best evidence: the clipper's planes are linear in homogeneous
    /// clip space and the near plane of constant depth N is z - N w = 0).
    pub const PROG_NEAR_PLANE: &str = "prog_near_plane";
    /// PA_SU_SC_MODE_CNTL.PERSP_CORR_DIS with a perspective barycentric input: every interpolant is linear in screen space (the field's name; Vulkan: NoPerspective).
    pub const PERSP_OFF: &str = "persp_corr_off";
    /// PERSP_CORR_DIS with PERSP_PULL_MODEL: the pull model hands the raw 1 / w terms, which no interpolation rule changes (best evidence: the field names a different input).
    pub const PERSP_PULL_MODEL: &str = "persp_pull_model_uncorrected";
    /// A zero x or y viewport scale under the conservative overestimate mode: the primitives collapse, and Vulkan's overestimate keeps them only where the device says so
    /// (`pastate::degenerate`; best evidence, no source gives the console's own result for a primitive of no area).
    pub const ZERO_SCALE_OVERESTIMATE: &str = "zero_scale_conservative_overestimate";
    /// A window-space position format, a mirrored viewport or a degenerate scale served by the position transform of the vertex form.
    pub const VERTEX_TRANSFORM: &str = "vertex_transform_form";
    /// The position transform of a draw with VTX_XY_FMT 1 and the clipper on: the planes x = +-w, y = +-w apply to the position as exported (best evidence: PA_CL_VTE_CNTL is the stage after the clipper).
    pub const XY_CLIP: &str = "vertex_format_xy_clip_planes";
}

const UCP_NAMES: [&str; 24] = [
    "register_unwritten:PA_CL_UCP_0_X", "register_unwritten:PA_CL_UCP_0_Y", "register_unwritten:PA_CL_UCP_0_Z", "register_unwritten:PA_CL_UCP_0_W",
    "register_unwritten:PA_CL_UCP_1_X", "register_unwritten:PA_CL_UCP_1_Y", "register_unwritten:PA_CL_UCP_1_Z", "register_unwritten:PA_CL_UCP_1_W",
    "register_unwritten:PA_CL_UCP_2_X", "register_unwritten:PA_CL_UCP_2_Y", "register_unwritten:PA_CL_UCP_2_Z", "register_unwritten:PA_CL_UCP_2_W",
    "register_unwritten:PA_CL_UCP_3_X", "register_unwritten:PA_CL_UCP_3_Y", "register_unwritten:PA_CL_UCP_3_Z", "register_unwritten:PA_CL_UCP_3_W",
    "register_unwritten:PA_CL_UCP_4_X", "register_unwritten:PA_CL_UCP_4_Y", "register_unwritten:PA_CL_UCP_4_Z", "register_unwritten:PA_CL_UCP_4_W",
    "register_unwritten:PA_CL_UCP_5_X", "register_unwritten:PA_CL_UCP_5_Y", "register_unwritten:PA_CL_UCP_5_Z", "register_unwritten:PA_CL_UCP_5_W"
];

const UCP_0: u32 = 0x285BC;
const PROG_NEAR_Z: u32 = 0x2861C;

/// The vertex position transform of a draw (`Geometry::xform`): the console's raw PA_CL_VTE_CNTL word and its viewport's effective words.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Xform {
    pub vte: u32,
    /// XSCALE, XOFFSET, YSCALE, YOFFSET, ZSCALE, ZOFFSET as the transform applies them: a disabled one is 1 or 0 (f32 bits).
    pub words: [u32; 6],
}

/// The words of viewport `n`'s transform as it applies them (`vte_words` for every case, the vertex formats included): a disabled scale is 1, a disabled offset 0.
pub fn effective_words(vte: u32, mut words: [u32; 6]) -> [u32; 6] {
    for (k, w) in words.iter_mut().enumerate() {
        if vte & (1 << k) == 0 {
            *w = (if k % 2 == 0 { 1.0f32 } else { 0.0 }).to_bits();
        }
    }
    words
}

/// Whether a viewport's transform needs the position transform of the vertex form: a window-space format (VTX_XY_FMT bit 8 or VTX_Z_FMT bit 9 set) or VTX_W0_FMT
/// clear (W0 holds 1/w), a mirrored x (negative XSCALE: Vulkan allows only a negative height), or a zero scale of a primitive that has a length (lines, points, the
/// line and point polygon modes, and, under the conservative overestimate mode, triangles in the fill mode as well: their primitives then touch pixels, `degenerate`): the
/// window coordinate is then the same at every vertex, which no Vulkan viewport holds. `plain`: a zero scale of triangles that cover nothing (`plain_triangles`); `zero_served`:
/// the conservative mode is off or the overestimate (the underestimate keeps `viewport`'s refusal).
pub fn needs_transform(vte: u32, eff: [u32; 6], plain: bool, zero_served: bool) -> bool {
    let [xs, _, ys, ..] = eff.map(f32::from_bits);
    let formats = vte & 0x300 != 0 || vte & 0x400 == 0;
    formats || xs < 0.0 || ((xs == 0.0 || ys == 0.0) && !plain && zero_served)
}

/// The degenerate primitives of a zero x or y viewport scale under the conservative overestimate mode (covpa2v3). Every vertex then has one window coordinate along that
/// axis, so a fill triangle is a segment (no area) and a line of the line mode, or a line, a segment of one point's length at most. Vulkan's overestimate covers every
/// pixel a primitive touches, but a primitive that collapses is kept only where the device says so (`VkPhysicalDeviceConservativeRasterizationPropertiesEXT`:
/// `degenerateTrianglesRasterized`, `degenerateLinesRasterized`; the mode applies to lines only with `conservativePointAndLineRasterization`); a point has no extent to lose.
/// Best evidence (G391, named; no source says what the console's conservative rasterizer does with a primitive of no area): the overestimate covers what the primitive
/// touches. `Triangles` for a fill triangle draw (or any triangle draw's fill), `Lines` for lines and the line polygon mode, `None` for everything else (no zero scale, no
/// overestimate, points). Cost: a few compares per draw that has a position transform; none for the rest.
pub fn degenerate(g: &Geometry, conservative: Conservative, topology: vk::PrimitiveTopology, polygon: vk::PolygonMode) -> Degenerate {
    let Some(x) = g.xform else { return Degenerate::None };
    let [xs, _, ys, ..] = x.words.map(f32::from_bits);
    if conservative != Conservative::Over || (xs != 0.0 && ys != 0.0) {
        return Degenerate::None;
    }
    use vk::PrimitiveTopology as T;
    match topology {
        T::POINT_LIST => Degenerate::None,
        T::LINE_LIST | T::LINE_STRIP | T::LINE_LIST_WITH_ADJACENCY | T::LINE_STRIP_WITH_ADJACENCY => Degenerate::Lines,
        _ if polygon == vk::PolygonMode::FILL => Degenerate::Triangles,
        _ if polygon == vk::PolygonMode::LINE => Degenerate::Lines,
        _ => Degenerate::None,
    }
}

/// The draw's second-form decision: the form of the program it needs (default: the stored form), or the first refusal by name. `clip_n` is `clip_normal`'s word; `g` the
/// geometry of viewport 0; `points` whether the draw rasterizes points; `offer` the device's report of the vertex stage's outputs (asked only when a distance is needed).
/// Cost: ten bit tests; a form draw reads at most 27 registers and one device report.
pub fn pa_form(regs: &Regs, clip_n: u32, g: &Geometry, _points: bool, offer: impl FnOnce() -> Offer) -> Result<PaForm, &'static str> {
    let ucp_on = (clip_n & 0x3F) as u8;
    let near_on = clip_n & (1 << 28) != 0 && clip_n & (1 << 26) == 0;
    let xform = g.xform.is_some();
    if ucp_on == 0 && !near_on && !xform {
        return Ok(PaForm::default());
    }
    if near_on {
        let n = f32::from_bits(proven(regs, PROG_NEAR_Z, "register_unwritten:PA_CL_PROG_NEAR_CLIP_Z")?);
        if !n.is_finite() {
            return Err(form_refusal::PROG_NEAR_NOT_FINITE);
        }
    }
    for k in 0..6u32 {
        if ucp_on >> k & 1 != 0 {
            for c in 0..4u32 {
                proven(regs, UCP_0 + 16 * k + 4 * c, UCP_NAMES[(4 * k + c) as usize])?;
            }
        }
    }
    let xy_clip = xform && g.xform.is_some_and(|x| x.vte & 0x100 != 0) && ctx(regs, 0x28810) & (1 << 16) == 0;
    let mut form = PaForm { ucp: 0, prog_near: near_on, xform, xy_clip, persp_off: false, ..PaForm::default() };
    let own = Layout::of(ctx(regs, 0x2881C));
    // The user planes: every plane declared (the one form of the program serves every enable), the enables read at run time; where the device's limits do not hold all six with the
    // stage's own distances, the draw's own enables are the planes declared (at most 63 forms of a program).
    let cull = if ucp_on != 0 && ctx(regs, 0x28810) & (1 << 17) != 0 { 0x80u8 } else { 0 };
    let report = offer();
    if ucp_on != 0 {
        form.ucp = 0x3F | cull;
        if offered(&report, own, form).is_err() {
            form.ucp = ucp_on | cull;
        }
    }
    offered(&report, own, form)?;
    Ok(form)
}

/// The device's answer for the clip and cull distances of `form` over the stage's own (`Layout`): the first thing it lacks, by name. The two Z planes count as the stored form's.
pub fn offered(report: &Offer, own: Layout, form: PaForm) -> Result<(), &'static str> {
    let (own_clip, own_cull) = own.counts();
    let (clips, culls) = (own_clip + form.clip_elements(), own_cull + form.cull_elements());
    if form.clip_elements() == 0 && form.cull_elements() == 0 {
        return Ok(());
    }
    if clips > 0 && !report.clip_distance {
        return Err(form_refusal::DEVICE_CLIP);
    }
    if clips > 0 && 2 + clips > report.max_clip {
        return Err(form_refusal::DEVICE_MAX_CLIP);
    }
    if culls > 0 && !report.cull_distance {
        return Err(form_refusal::DEVICE_CULL);
    }
    if culls > 0 && culls > report.max_cull {
        return Err(form_refusal::DEVICE_MAX_CULL);
    }
    if report.max_combined != 0 && 2 + clips + culls > report.max_combined {
        return Err(form_refusal::DEVICE_MAX_COMBINED);
    }
    Ok(())
}

/// Whether PA_SU_SC_MODE_CNTL.PERSP_CORR_DIS (bit 20) changes the pixel stage's interpolation: set, with a perspective barycentric input enabled (SPI_PS_INPUT_ENA
/// bits 0..2). Else the bit does nothing a program can read. Cost: two bit tests.
pub fn persp_off(regs: &Regs) -> bool {
    ctx(regs, MODE_CNTL) & (1 << 20) != 0 && ctx(regs, SPI_PS_INPUT_ENA) & 7 != 0
}

/// The `PA_SU_SC_MODE_CNTL` the sealed assembly check reads: PERSP_CORR_DIS (bit 20) cleared when the pixel form serves it.
pub fn mode_for_form(mode: u32, form: PaForm) -> u32 {
    if form.persp_off { mode & !(1 << 20) } else { mode }
}

/// PA_CL_CLIP_CNTL as the sealed `clip_volume` and `viewport_clamp` predicates read it for a draw with a vertex form: the user planes served by the form cleared (their enables are
/// the form's); with the position transform or the programmable near plane both Z clip disables set (bits 26, 27: the form clips z by distances and Vulkan's depth clip is off with the
/// depth clamped, the clamp range being the console's), the programmable near enable cleared. Cost: three bit tests.
pub fn clip_for_form(clip_n: u32, form: PaForm) -> u32 {
    let mut clip = clip_n;
    if form.ucp & 0x3F != 0 {
        clip &= !0x3F;
    }
    if form.prog_near || form.xform {
        clip = (clip & !(1 << 28)) | 3 << 26;
    }
    clip
}

/// The clip control dword of a draw whose vertex form clips z by distances (`prog_near` or `xform`): bit 0 the near plane clips, bit 1 the far plane, from the two Z clip disables
/// of the draw's own clip word (PA_CL_CLIP_CNTL after `clip_normal`). The form's planes are the raw position's: near `a z + b w`, far `w - z` (`vertex_block`).
pub fn form_plane_bits(clip_n: u32) -> u32 {
    u32::from(clip_n & (1 << 26) == 0) | u32::from(clip_n & (1 << 27) == 0) << 1
}

/// The vertex form block (`rdna::translate::VERTEX_FORM_DWORDS` dwords) of a draw: the user planes, the control dword (bits 0..5 the planes that act, bit 6 the x and y planes), the near
/// plane's factors, PA_CL_VTE_CNTL, the console's viewport words as the transform applies them and the Vulkan viewport the form converts to (the render area `area`, depth 0 to 1,
/// `negative_one` for VK_EXT_depth_clip_control's range of -1 to 1). Cost: 24 register loads and 40 stores, once per form draw.
pub fn vertex_block(regs: &Regs, form: PaForm, clip_n: u32, area: (u32, u32), g: &Geometry, negative_one: bool) -> [u32; 40] {
    use rdna::translate::{VF_CONTROL, VF_NEAR_A, VF_NEAR_B, VF_PLANES, VF_TARGET, VF_VIEWPORT, VF_VTE};
    let mut b = [0u32; 40];
    for k in 0..6u32 {
        if form.ucp >> k & 1 != 0 {
            for c in 0..4u32 {
                b[(VF_PLANES + 4 * k + c) as usize] = ctx(regs, UCP_0 + 16 * k + 4 * c);
            }
        }
    }
    let acts = (clip_n & 0x3F) as u8 & form.ucp & 0x3F;
    b[VF_CONTROL as usize] = u32::from(acts) | u32::from(form.xy_clip) << 6;
    // The near plane: z >= 0 of the 0..w clip space, z + w >= 0 of the -w..w one (DX_CLIP_SPACE_DEF clear), z - N w >= 0 of the programmable one.
    let (a, nb) = if form.prog_near {
        (1.0f32, -f32::from_bits(ctx(regs, PROG_NEAR_Z)))
    } else if clip_n & (1 << 19) == 0 {
        (1.0, 1.0)
    } else {
        (1.0, 0.0)
    };
    b[VF_NEAR_A as usize] = a.to_bits();
    b[VF_NEAR_B as usize] = nb.to_bits();
    if let Some(x) = g.xform {
        b[VF_VTE as usize] = x.vte;
        b[VF_VIEWPORT as usize..VF_VIEWPORT as usize + 6].copy_from_slice(&x.words);
        let (w, h) = (area.0 as f32, area.1 as f32);
        let (zi, zo) = if negative_one { (2.0f32, 0.5f32) } else { (1.0, 0.0) };
        b[VF_TARGET as usize..VF_TARGET as usize + 6].copy_from_slice(&[2.0 / w, w / 2.0, 2.0 / h, h / 2.0, zi, zo].map(f32::to_bits));
    }
    b
}

/// The name a draw's vertex form is refused by when the program's vertex stage cannot be given one (a store with no forms, or a stage with no clip control dword): the name
/// the state had before the forms existed.
pub fn unserved(form: PaForm) -> &'static str {
    if form.ucp != 0 {
        super::drawstate::refusal::CLIP_PLANES
    } else if form.prog_near {
        "raster_state:PA_CL_CLIP_CNTL.ZCLIP_PROG_NEAR_ENA"
    } else {
        super::drawstate::refusal::VIEWPORT_VERTEX_FORMAT
    }
}

/// Whether the draw rasterizes points: a point list, or the point polygon mode (from the registers: the primitive type 1 of VGT_PRIMITIVE_TYPE and PA_SU_SC_MODE_CNTL's polygon mode).
pub fn draws_points(regs: &Regs) -> bool {
    regs.get(super::regs::Space::Uc, 0x242) & 0x3F == 1 || super::drawstate::polygon_mode(ctx(regs, MODE_CNTL), false) == Ok(vk::PolygonMode::POINT)
}

/// The census names of the second forms a drawn draw is served by, and the notes of the bits that are inert or read by best evidence (`form_note`), from the registers
/// the draw held (the decision itself, `pa_form`, needed the device; the names do not). Cost: a few bit tests, no allocation for a draw with none of the states.
pub fn form_notes(regs: &Regs, area: (u32, u32), notes: &mut Vec<&'static str>) {
    let clip_n = clip_normal(ctx(regs, 0x28810), super::drawstate::polygon_mode(ctx(regs, MODE_CNTL), false) == Ok(vk::PolygonMode::FILL));
    let ucp_on = clip_n & 0x3F != 0;
    let near_on = clip_n & (1 << 28) != 0 && clip_n & (1 << 26) == 0;
    let g = geometry(regs, 0, area, || plain_triangles(regs));
    if ucp_on {
        if Layout::of(ctx(regs, 0x2881C)).counts().0 > 0 {
            notes.push(form_note::UCP_WITH_OWN_CLIP);
        }
        if draws_points(regs) && ctx(regs, 0x28810) & (7 << 13) != 0 {
            notes.push(form_note::UCP_POINT_RULE);
        }
    }
    if near_on {
        notes.push(form_note::PROG_NEAR_PLANE);
    }
    if let Some(x) = g.xform {
        notes.push(form_note::VERTEX_TRANSFORM);
        let [xs, _, ys, ..] = x.words.map(f32::from_bits);
        if (xs == 0.0 || ys == 0.0) && matches!(conservative(regs), Ok(Conservative::Over)) {
            notes.push(form_note::ZERO_SCALE_OVERESTIMATE);
        }
        if x.vte & 0x100 != 0 && ctx(regs, 0x28810) & (1 << 16) == 0 {
            notes.push(form_note::XY_CLIP);
        }
    }
    if persp_off(regs) {
        notes.push(form_note::PERSP_OFF);
        if ctx(regs, SPI_PS_INPUT_ENA) & 8 != 0 {
            notes.push(form_note::PERSP_PULL_MODEL);
        }
    }
}
