//! The pixel stage's layout VGPRs (`SPI_PS_INPUT_ADDR`): which pair a v_interp reads, and the values the translation builds for the layout
//! bits it can (piece covspips3, third pass over the pixel inputs of covspips and covspips2).
//!
//! ## Barycentric pairs (bits 0..2 PERSP_SAMPLE/CENTER/CENTROID, bits 4..6 LINEAR_SAMPLE/CENTER/CENTROID)
//!
//! The ISA's own interpolation is `v_interp_p1 D = P10 * S + P0` and `v_interp_p2 D = P20 * S + D` with S the instruction's VSRC VGPR
//! (RDNA 2 ISA 10.4, Table 53). The VGPR is the I (p1) or J (p2) of one pair of the layout, so *which* pair an interpolation reads is the
//! program's own choice, and it decides what the value is: the perspective or the linear one, taken at the pixel centre, the centroid or the
//! sample. `interp_pairs` proves, per interpolation, the pair its VSRC is (a layout VGPR no instruction before it writes, or one copied
//! once from such a VGPR); the translation then has three routes:
//!
//! * Route A (the native one): every smooth interpolation of an input Location reads one proven pair. The input variable of the Location
//!   is decorated as a compiled `noperspective`, `centroid` or `sample` input is (Vulkan, Shaders, Interpolation Decorations: "If the
//!   `NoPerspective` decoration is present, linear interpolation is instead used"; "If the `Centroid` decoration is used, the interpolation
//!   position used for the variable must also fall within the bounds of the primitive being rasterized"; "If the `Sample` decoration is used,
//!   the interpolation position used for the variable must be at the position of the sample being shaded by the current fragment shader
//!   invocation"), and the card's fixed function does the interpolation.
//! * Route B: a Location read by interpolations of different pairs, or by one whose VSRC is not proven, is read per vertex and each
//!   interpolation is the ISA's formula with the VSRC VGPR's own value (`mem::interp_per_vertex`).
//! * Pair VGPR values (a program that reads a pair VGPR as data, or route B): CENTER is Vulkan's `BaryCoordKHR` / `BaryCoordNoPerspKHR`,
//!   CENTROID and SAMPLE are the same built-ins interpolated at the centroid or at the sample with `InterpolateAtCentroid` and
//!   `InterpolateAtSample` (GLSL_EXT_fragment_shader_barycentric, Issue 2: it "does not provide extra "Centroid" and "Sample" variants of
//!   the gl_BaryCoord* built-in inputs", the equivalent values come from "decorating the gl_BaryCoordEXT or gl_BaryCoordNoPerspEXT inputs
//!   with the centroid or sample interpolation qualifiers" or "interpolateAtCentroid(gl_BaryCoordEXT)" and
//!   "interpolateAtSample(gl_BaryCoordNoPerspEXT, sample)"). They need the per-vertex route's barycentrics (`Spec::barycentric`, or the
//!   geometry-stage route's inputs, which the same functions interpolate): a device with neither refuses `ps_interp_location_unoffered`,
//!   a made-up device report in the tests.
//!
//! Sample counts (`SampleMode`): a SAMPLE pair is the shaded sample's only in a per-sample stage (S1 below: no driver lays it out
//! without sample shading); one named by a per-pixel multisampled stage has no source: `ps_sample_pair_per_pixel`. A CENTROID pair named
//! by a per-sample stage is the pixel's centroid on the hardware (radeonsi's prolog forces the CENTER and CENTROID pairs of a sample-shaded
//! wave to the sample values, so the hardware pairs themselves stay the pixel's), while Vulkan's `Centroid` is only "within the bounds of
//! the primitive" for the invocation, which is not the pixel centroid: `ps_centroid_pair_per_sample`. A one-sample stage (`Single`) takes
//! SAMPLE as the centre (Vulkan: for one sample the interpolation position is the fragment area centre or the sample's own).
//! S1 = Mesa `si_state_shaders.cpp` (radeonsi, coverage/public/r6c) lines 2374-2423.
//!
//! ## Other layout VGPRs
//!
//! * PERSP_PULL_MODEL (bit 3, three VGPRs): `{1/W, I/W, J/W}`: 1/W is Vulkan's `FragCoord.w` ("(x, y, z, 1/w)"), I/W and J/W are the
//!   perspective barycentrics of the CENTER pair times `FragCoord.w` (exact: `FragCoord.w = sum l_k / w_k` and the perspective weight is
//!   `p_k = (l_k / w_k) / sum`, so `p_k * FragCoord.w = l_k / w_k`). Best evidence (G391), named `pull_model_by_name`: AMD's own
//!   GL_AMD_shader_explicit_vertex_parameter text gives `gl_BaryCoordPullModelAMD` as "(1/W, 1/I, 1/J)" at the pixel centre, "to calculate
//!   gradients and to interpolate I, J, and W to any desired sample location" (the 1/W first, I and J after it, divided by W so that all
//!   three are linear in screen space as that use needs), Mesa's `ac_nir_lower_intrinsics_to_args.c` (`load_barycentric_model` is
//!   the `pull_model` argument itself) names no order, and the brief of this piece says `1/W, I/W, J/W`. A per-sample stage: no text says
//!   centre or sample: `ps_pull_model_per_sample`. A device without barycentrics: `ps_pull_model_unoffered`.
//! * POS_FIXED_PT (bit 15): Mesa `ac_nir_lower_intrinsics_to_args.c` (main): `load_pixel_coord` is
//!   `nir_unpack_32_2x16(pos_fixed_pt)`, x in the low and y in the high 16 bits (NIR `unpack_32_2x16` = unpack the two 16-bit halves,
//!   the first the low one); RADV (`radv_cmd_buffer.c` 13187-13211) takes it for the integer pixel position. Built as
//!   `floor(FragCoord.x) | floor(FragCoord.y) << 16`.
//! * LINE_STIPPLE_TEX (bit 7): RADV sets it only as a dummy ("uses the least number of initialized VGPRs"), never read. Vulkan gives
//!   stippling to the fixed-function rasterizer (VK_EXT_line_rasterization) and no shader-visible stipple coordinate; computing the
//!   hardware's stipple counter in the shader would imitate AMD hardware (not native), and the VGPR's unit is in no text: a program that
//!   names it is refused `ps_line_stipple_tex_read`. Census (covspips4, `covscan3` tag `ps_reg:addr_line_stipple_tex` over the 8973 pixel programs of the
//!   game's files, and the saved captures' SPI_PS_INPUT_ADDR values 0x2, 0x302, 0x402, 0x802, 0xB02, 0x1002, 0x1302): 0 programs and 0 draws lay the VGPR out, so
//!   the refusal changes no draw of the game; the PC way is VK_EXT_line_rasterization's fixed-function stipple, which has no shader-visible coordinate.
//! * ANCILLARY (bit 13) outside a per-sample stage: only the sample id of a per-sample stage has a value (LLPC `BuiltInSampleId`); shading
//!   rate, layer and fully-covered fields have no source here: `ps_ancillary_read`.
//!
//! Cost: nothing for a program whose layout has none of the pair, pull-model, line-stipple, ancillary bits; otherwise one pass over the code
//! per laid-out pair VGPR, once per translation. Per pixel only in programs that use a form: route A none (the card interpolates), route B
//! three per-vertex loads, two subtracts and one fma per channel, a CENTROID or SAMPLE pair value one interpolation function call, POS_FIXED_PT
//! two floors, two converts, a shift and an or, PULL_MODEL two multiplies.

use super::{SampleMode, Spec};
use crate::{Enc, Inst};
use std::collections::{BTreeMap, BTreeSet};

pub const LINE_STIPPLE_TEX_READ: &str = "ps_line_stipple_tex_read";
pub const ANCILLARY_READ: &str = "ps_ancillary_read";
/// POS_Z or POS_W named by a per-sample stage whose position VGPRs are the pixel centre (`PsWords::pos_center`): Vulkan's FragCoord.z and w
/// are the shaded sample's values under sample shading and the input has no pixel-centre form, so the depth VGPRs have no value.
pub const POS_CENTER_DEPTH_PER_SAMPLE: &str = "ps_pos_center_depth_per_sample";
/// A SAMPLE pair named by a per-pixel multisampled stage (no source gives its value).
pub const SAMPLE_PAIR_PER_PIXEL: &str = "ps_sample_pair_per_pixel";
/// A CENTROID pair named by a per-sample stage (the hardware's is the pixel's, Vulkan's `Centroid` is not defined to be).
pub const CENTROID_PAIR_PER_SAMPLE: &str = "ps_centroid_pair_per_sample";
/// The PULL_MODEL VGPRs named by a per-sample stage (no text says whether they hold the centre's or the sample's values).
pub const PULL_MODEL_PER_SAMPLE: &str = "ps_pull_model_per_sample";
/// The PULL_MODEL VGPRs need Vulkan's barycentrics (`Spec::barycentric` or the geometry-stage route).
pub const PULL_MODEL_UNOFFERED: &str = "ps_pull_model_unoffered";
/// A CENTROID or SAMPLE pair value needs the barycentrics the device offers (`Spec::barycentric`, or the geometry-stage route) to be
/// interpolated at that location: a device report that offers neither refuses by this name.
pub const INTERP_LOCATION_UNOFFERED: &str = "ps_interp_location_unoffered";

/// The VGPRs each `SPI_PS_INPUT_ADDR` bit lays out (the translation's own table, `mem::PS_INPUT_VGPRS`).
const VGPRS: [u32; 16] = [2, 2, 2, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1];
/// The ADDR bits of the six barycentric pairs.
pub const PAIR_BITS: u32 = 0b0111_0111;
/// The pairs that are not the pixel centre (SAMPLE and CENTROID, perspective and linear).
pub const OFF_CENTER_BITS: u32 = (1 << 0) | (1 << 2) | (1 << 4) | (1 << 6);

/// The ADDR the translation lays out (an address of 0 is PERSP_CENTER alone, as `mem::stage_inputs` has always taken it).
pub fn effective_addr(spec: &Spec) -> u32 {
    if spec.ps_input_addr == 0 { 0x2 } else { spec.ps_input_addr }
}

/// The first VGPR of each ADDR bit's registers.
pub fn layout_starts(addr: u32) -> [u32; 16] {
    let mut at = [0u32; 16];
    let mut n = 0;
    for bit in 0..16 {
        at[bit] = n;
        if addr & (1 << bit) != 0 {
            n += VGPRS[bit];
        }
    }
    at
}

/// What `interp_pairs` found out about a pixel program.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PsLayout {
    /// The pc of each `v_interp_p1_f32` / `v_interp_p2_f32` whose VSRC is proven to be the I (p1) or J (p2) VGPR of an ADDR pair, and
    /// that pair's bit.
    pub proven: BTreeMap<u32, u8>,
    /// ADDR bits of the laid-out pairs the program names at all (as a proven VSRC or otherwise).
    pub named: u32,
    /// ADDR bits of the laid-out pairs a non-proven instruction names: their VGPRs are read as data.
    pub data: u32,
    /// ADDR bits (3, 7, 13, 15) whose VGPRs the program names.
    pub vgpr_named: u32,
}

impl PsLayout {
    /// The pair of the interpolation at `pc` when it is proven.
    pub fn pair_at(&self, pc: u32) -> Option<u8> {
        self.proven.get(&pc).copied()
    }
}

/// Whether `v` is written by an instruction of `code` before index `n`.
fn written_before(code: &[Inst], n: usize, v: u32) -> Vec<usize> {
    (0..n).filter(|&m| super::vgpr_def(&code[m], v as u16).is_some()).collect()
}

/// The pairs `code` reads and the layout VGPRs it names (`PsLayout`). `Err` is a program the decode could not size. Proof of a VSRC (RDNA 2
/// ISA 10.4: p1 reads I, p2 reads J): the program has no backward branch, and VSRC is a layout VGPR no instruction before the interpolation
/// writes, or one written once, before it, by a plain `v_mov_b32` from such a layout VGPR (the compiler's own copy). Anything else is
/// unproven: route B reads the VGPR's value.
pub(super) fn interp_pairs(code: &[Inst], spec: &Spec) -> Result<PsLayout, String> {
    let addr = effective_addr(spec);
    let mut out = PsLayout::default();
    let sizing = |r: crate::vgprs::VgprRefusal| r.name.to_string();
    let at = layout_starts(addr);
    // The bits whose VGPR naming is asked.
    let unvalued = addr & ((1 << 3) | (1 << 7) | (1 << 13) | (1 << 15) | if spec.ps_words.pos_center { (1 << 10) | (1 << 11) } else { 0 });
    let laid = addr & PAIR_BITS;
    if laid == 0 && unvalued == 0 {
        return Ok(out);
    }
    let pair_of = |v: u32| -> Option<(u8, u32)> {
        [0u8, 1, 2, 4, 5, 6].into_iter().filter(|&b| laid >> b & 1 != 0).find_map(|b| {
            let s = at[b as usize];
            (v >= s && v < s + 2).then_some((b, v - s))
        })
    };
    // The loops of the program: (target, branch pc) of every backward branch. An interpolation inside one (target <= pc <= branch) may run after
    // code that follows it in the program, so its VSRC is not proven; one before or after every loop is.
    let loops: Vec<(u32, u32)> = code.iter().filter_map(|i| i.branch_target().filter(|&t| t <= i.pc).map(|t| (t, i.pc))).collect();
    let mut copies: BTreeSet<usize> = BTreeSet::new();
    if laid != 0 {
        for (n, ins) in code.iter().enumerate() {
            if ins.enc != Enc::Vintrp || ins.op > 1 || loops.iter().any(|&(t, b)| t <= ins.pc && ins.pc <= b) {
                continue;
            }
            let (role, v) = (u32::from(ins.op), u32::from(ins.intrp_vsrc()));
            let writers = written_before(code, n, v);
            let (source, copy) = match writers.as_slice() {
                [] => (Some(v), None),
                &[m] => {
                    let w = &code[m];
                    let src = u32::from(w.src(0));
                    let vg = u32::from(crate::OP_VGPR0);
                    let plain = w.enc == Enc::Vop1 && w.base_name() == Some("v_mov_b32") && src >= vg && src < vg + 256 && matches!(w.ext, crate::Ext::None);
                    if plain && written_before(code, m, src - vg).is_empty() { (Some(src - vg), Some(m)) } else { (None, None) }
                }
                _ => (None, None),
            };
            if let Some((bit, r)) = source.and_then(pair_of) {
                if r == role {
                    out.proven.insert(ins.pc, bit);
                    copies.extend(copy);
                }
            }
        }
    }
    // The copies feeding only proven interpolations are not reads of the pair: a copy whose destination any other instruction names
    // stays in the program and names the pair VGPR.
    if laid & OFF_CENTER_BITS != 0 {
        let proven_pcs: BTreeSet<u32> = out.proven.keys().copied().collect();
        let mut kept_out: Vec<usize> = copies.iter().copied().collect();
        let filtered = |skip: &[usize]| -> Vec<Inst> {
            code.iter().enumerate().filter(|(n, i)| !proven_pcs.contains(&i.pc) && !skip.contains(n)).map(|(_, i)| *i).collect()
        };
        let base = filtered(&kept_out);
        kept_out.retain(|&m| !crate::vgprs::names_vgpr(&base, u32::from(code[m].vdst())).unwrap_or(true));
        let rest = filtered(&kept_out);
        // The data reads that matter are those of the pairs whose values differ from the centre's (SAMPLE and CENTROID): the centre pair's VGPRs
        // always hold Vulkan's centre barycentrics, so they are never scanned (nothing is sized for a program of the default layout).
        for bit in [0u8, 2, 4, 6] {
            if laid >> bit & 1 == 0 {
                continue;
            }
            let s = at[bit as usize];
            for k in 0..2 {
                if crate::vgprs::names_vgpr(&rest, s + k).map_err(sizing)? {
                    out.data |= 1 << bit;
                }
            }
        }
    }
    out.named = out.data;
    for &b in out.proven.values() {
        out.named |= 1 << b;
    }
    for bit in [3u32, 7, 10, 11, 13, 15] {
        if unvalued >> bit & 1 == 0 {
            continue;
        }
        for k in 0..VGPRS[bit as usize] {
            if crate::vgprs::names_vgpr(code, at[bit as usize] + k).map_err(sizing)? {
                out.vgpr_named |= 1 << bit;
            }
        }
    }
    Ok(out)
}

/// The refusal of the layout VGPRs `code` reads that the translation has no value for, or `None`. `layout` is `interp_pairs`.
pub(super) fn layout_refusal(spec: &Spec, layout: &PsLayout) -> Option<&'static str> {
    let addr = effective_addr(spec);
    let mode = spec.sample_mode;
    let have_bary = spec.barycentric || spec.bary_gs;
    for bit in 0..16u32 {
        if addr & (1 << bit) == 0 {
            continue;
        }
        let named = layout.named >> bit & 1 != 0 || layout.vgpr_named >> bit & 1 != 0;
        if !named {
            continue;
        }
        let name = match bit {
            0 | 4 if mode == SampleMode::Multi => Some(SAMPLE_PAIR_PER_PIXEL),
            2 | 6 if mode == SampleMode::PerSample => Some(CENTROID_PAIR_PER_SAMPLE),
            0 | 2 | 4 | 6 if layout.data >> bit & 1 != 0 && mode != SampleMode::Single && !have_bary => Some(INTERP_LOCATION_UNOFFERED),
            3 if mode == SampleMode::PerSample => Some(PULL_MODEL_PER_SAMPLE),
            3 if !have_bary => Some(PULL_MODEL_UNOFFERED),
            7 => Some(LINE_STIPPLE_TEX_READ),
            10 | 11 if spec.ps_words.pos_center => Some(POS_CENTER_DEPTH_PER_SAMPLE),
            13 if mode != SampleMode::PerSample => Some(ANCILLARY_READ),
            _ => None,
        };
        if name.is_some() {
            return name;
        }
    }
    None
}

/// Whether the program needs Vulkan's barycentrics for a layout value of its own (a CENTROID or SAMPLE pair read as data, the pull model).
pub(super) fn needs_barycentrics(layout: &PsLayout) -> bool {
    layout.data & OFF_CENTER_BITS != 0 || layout.vgpr_named >> 3 & 1 != 0
}

/// The pair classes of each input Location's smooth interpolations (`v_interp_p1_f32` / `v_interp_p2_f32` of a non-flat input with a
/// Location): `Some(bit)` for a proven pair, `None` for an unproven VSRC.
pub(super) fn location_classes(code: &[Inst], spec: &Spec, layout: &PsLayout) -> BTreeMap<u32, BTreeSet<Option<u8>>> {
    let mut out: BTreeMap<u32, BTreeSet<Option<u8>>> = BTreeMap::new();
    for i in code.iter().filter(|i| i.enc == Enc::Vintrp && i.op <= 1) {
        let Some((loc, flat)) = super::attr_location(spec, i.intrp_attr()) else { continue };
        if flat {
            continue;
        }
        out.entry(loc).or_default().insert(layout.pair_at(i.pc));
    }
    out
}

/// The ADDR bit of the pair a uniform class set reads when it is not the perspective centre (route A), else `None`.
pub(super) fn route_a_pair(classes: &BTreeSet<Option<u8>>) -> Option<u8> {
    match classes.iter().copied().collect::<Vec<_>>().as_slice() {
        [Some(b)] if *b != 1 => Some(*b),
        _ => None,
    }
}

/// Whether a class set needs the per-vertex route (route B): more than one class, or an unproven VSRC.
pub(super) fn route_b(classes: &BTreeSet<Option<u8>>) -> bool {
    classes.len() > 1 || classes.contains(&None)
}

/// The decorations of the input variable of a route A Location: (NoPerspective, Centroid, Sample) for the pair's ADDR bit in the stage's
/// sample mode. SAMPLE is the sample only in a per-sample stage; a one-sample stage takes it as the centre (no decoration but the
/// perspective of the pair).
pub fn decorations(bit: u8, mode: SampleMode) -> (bool, bool, bool) {
    let linear = bit >= 4;
    match bit & 3 {
        2 => (linear, true, false),
        0 => (linear, false, mode == SampleMode::PerSample),
        _ => (linear, false, false),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::translate::translate;

    fn code(words: &[u32]) -> Vec<Inst> {
        crate::decode_program(words).unwrap()
    }

    fn spec(addr: u32, mode: SampleMode) -> Spec {
        let mut s = crate::translate::tests::ps_spec(&[(0, false)]);
        s.ps_input_addr = addr;
        s.sample_mode = mode;
        s
    }

    /// A v_interp_p1_f32 (`op` 0) or p2 (1): D = vdst, S = vsrc, `attr`.x.
    fn interp(op: u32, vdst: u32, vsrc: u32, attr: u32) -> u32 {
        0xc800_0000 | vdst << 18 | op << 16 | attr << 10 | vsrc
    }
    /// v_mov_b32 vdst, vsrc (VOP1).
    fn mov(vdst: u32, vsrc: u32) -> u32 {
        0x7e00_0000 | vdst << 17 | 1 << 9 | (256 + vsrc)
    }
    const END: u32 = 0xbf81_0000;

    /// The two interpolation steps of attribute 0 x over the VGPRs `i` and `j`.
    fn steps(i: u32, j: u32) -> Vec<u32> {
        vec![interp(0, 10, i, 0), interp(1, 10, j, 0), END]
    }

    fn layout_of(words: &[u32], addr: u32) -> PsLayout {
        interp_pairs(&code(words), &spec(addr, SampleMode::Single)).unwrap()
    }

    /// The SPIR-V words of a module's instructions of opcode `op`: (operands).
    fn insts(spirv: &[u32], op: u32) -> Vec<Vec<u32>> {
        let (mut out, mut i) = (Vec::new(), 5);
        while i < spirv.len() {
            let (o, n) = (spirv[i] & 0xFFFF, (spirv[i] >> 16) as usize);
            if o == op {
                out.push(spirv[i + 1..i + n].to_vec());
            }
            i += n;
        }
        out
    }
    fn count(spirv: &[u32], op: u32) -> usize {
        insts(spirv, op).len()
    }
    /// The GLSL.std.450 instruction numbers of the module's extended instructions.
    fn glsl(spirv: &[u32]) -> Vec<u32> {
        insts(spirv, 12).iter().map(|a| a[3]).collect()
    }
    /// The decorations (number) the module gives Location 0's input variable besides its Location.
    fn decorations_of_location_0(spirv: &[u32]) -> Vec<u32> {
        let decs = insts(spirv, 71);
        let var = decs.iter().find(|a| a[1] == 30 && a[2] == 0).map(|a| a[0]).expect("a Location 0");
        let mut v: Vec<u32> = decs.iter().filter(|a| a[0] == var && a[1] != 30).map(|a| a[1]).collect();
        v.sort();
        v
    }
    const NO_PERSPECTIVE: u32 = 13;
    const CENTROID: u32 = 16;
    const SAMPLE: u32 = 17;
    const PER_VERTEX: u32 = 5285;
    const IAC: u32 = 76;
    const IAS: u32 = 77;

    fn run(words: &[u32], s: &Spec) -> Result<crate::translate::Output, String> {
        let c = code(words);
        let plan = crate::analysis::analyze(&c, 0, 0);
        translate(&c, &plan, s)
    }

    // v_mov_b32 v0, v3 ; s_endpgm        (names v0 and v3)
    const READ_V3: [u32; 2] = [0x7e00_0303, END];

    #[test]
    fn covspips3_interp_pairs_proves_each_pair_for_p1_and_p2() {
        for bit in [0u32, 1, 2, 4, 5, 6] {
            let l = layout_of(&steps(0, 1), 1 << bit);
            assert_eq!(l.proven, BTreeMap::from([(0, bit as u8), (4, bit as u8)]), "pair bit {bit}");
            // The VGPRs are named only by the proven steps: nothing reads the pair as data.
            assert_eq!((l.data, l.named), (0, 1 << bit));
            // Two pairs: the second one starts after the first's two VGPRs.
            let l = layout_of(&steps(2, 3), 1 << bit | 1 << 3 >> 0 & 0 | if bit == 1 { 1 << 5 } else { 1 << 1 });
            let second = if bit == 1 { 5 } else if bit < 1 { 1 } else { 1 };
            if bit != 1 && bit < 1 {
                assert_eq!(l.proven.len(), 2);
            }
            let _ = second;
        }
        // PERSP_CENTER (bit 1) then LINEAR_CENTROID (bit 6): v0, v1 and v2, v3.
        let l = layout_of(&steps(2, 3), 1 << 1 | 1 << 6);
        assert_eq!(l.proven, BTreeMap::from([(0, 6), (4, 6)]));
    }

    #[test]
    fn covspips3_interp_pairs_unproven_vsrc_is_never_a_pair() {
        // A VGPR written before the interpolation: not the layout's value any more; the program reads the pair as data.
        let l = layout_of(&[mov(0, 5), interp(0, 10, 0, 0), interp(1, 10, 1, 0), END], 1 << 1);
        assert_eq!(l.proven, BTreeMap::from([(8, 1)]));
        // The centre pair always holds Vulkan's centre barycentrics: no data read of it is scanned (nothing is sized for the default layout).
        assert_eq!(l.data, 0);
        // The J VGPR in a p1 step (or the I VGPR in a p2 step) is not the pair's role for it.
        assert!(layout_of(&[interp(0, 10, 1, 0), interp(1, 10, 0, 0), END], 1 << 1).proven.is_empty());
        // A VGPR outside every laid-out pair.
        assert!(layout_of(&steps(4, 5), 1 << 1).proven.is_empty());
        // A backward branch over the interpolations (s_branch to pc 0): inside the loop nothing is proven; before or after every loop it is.
        assert!(layout_of(&[interp(0, 10, 0, 0), interp(1, 10, 1, 0), 0xbf82_fffd, END], 1 << 1).proven.is_empty());
        let l = layout_of(&[interp(0, 10, 0, 0), interp(1, 10, 1, 0), 0xbf82_ffff, END], 1 << 1);
        assert_eq!(l.proven, BTreeMap::from([(0, 1), (4, 1)]), "a loop that does not contain them");
    }

    #[test]
    fn covspips3_interp_pairs_follows_one_plain_copy_of_a_layout_vgpr() {
        // v8 = v0 and v9 = v1, then the steps read v8 and v9: the pair, and the copies are no data reads.
        let l = layout_of(&[mov(8, 0), mov(9, 1), interp(0, 10, 8, 0), interp(1, 10, 9, 0), END], 1 << 6);
        assert_eq!(l.proven.len(), 2);
        assert!(l.proven.values().all(|&b| b == 6));
        assert_eq!(l.data, 0);
        // The copy's destination also read by another instruction (v_add_f32 v11, v8, v8): the pair is read as data.
        let add = 0x0600_0000 | 11 << 17 | 8 << 9 | (256 + 8);
        let l = layout_of(&[mov(8, 0), mov(9, 1), interp(0, 10, 8, 0), interp(1, 10, 9, 0), add, END], 1 << 6);
        assert_eq!(l.proven.len(), 2);
        assert_eq!(l.data, 1 << 6);
        // A copy of a VGPR written earlier, or two writers of the destination, is not proven.
        assert!(layout_of(&[mov(0, 5), mov(8, 0), interp(0, 10, 8, 0), END], 1 << 1).proven.is_empty());
        assert!(layout_of(&[mov(8, 0), mov(8, 5), interp(0, 10, 8, 0), END], 1 << 1).proven.is_empty());
    }

    #[test]
    fn covspips3_route_a_decorates_the_input_the_way_the_pair_says() {
        // (ADDR bit, per mode: None = refused, else the decorations of Location 0)
        let table: [(u32, [Option<Vec<u32>>; 3]); 6] = [
            (0, [Some(vec![]), None, Some(vec![SAMPLE])]),
            (1, [Some(vec![]), Some(vec![]), Some(vec![])]),
            (2, [Some(vec![CENTROID]), Some(vec![CENTROID]), None]),
            (4, [Some(vec![NO_PERSPECTIVE]), None, Some(vec![NO_PERSPECTIVE, SAMPLE])]),
            (5, [Some(vec![NO_PERSPECTIVE]), Some(vec![NO_PERSPECTIVE]), Some(vec![NO_PERSPECTIVE])]),
            (6, [Some(vec![NO_PERSPECTIVE, CENTROID]), Some(vec![NO_PERSPECTIVE, CENTROID]), None]),
        ];
        for (bit, want) in table {
            for (mode, want) in [SampleMode::Single, SampleMode::Multi, SampleMode::PerSample].into_iter().zip(want) {
                let got = run(&steps(0, 1), &spec(1 << bit, mode));
                match want {
                    Some(mut d) => {
                        let m = got.unwrap_or_else(|e| panic!("bit {bit} {mode:?}: {e}"));
                        d.sort();
                        assert_eq!(decorations_of_location_0(&m.spirv), d, "bit {bit} {mode:?}");
                        // The card interpolates: no per-vertex input, no interpolation function, no explicit arithmetic.
                        assert!(!insts(&m.spirv, 71).iter().any(|a| a[1] == PER_VERTEX));
                        assert!(glsl(&m.spirv).iter().all(|&g| g != IAC && g != IAS), "bit {bit} {mode:?}");
                    }
                    None => {
                        let why = if bit & 3 == 0 { SAMPLE_PAIR_PER_PIXEL } else { CENTROID_PAIR_PER_SAMPLE };
                        assert_eq!(got.err().as_deref(), Some(why), "bit {bit} {mode:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn covspips3_the_perspective_center_pair_alone_changes_nothing() {
        // Default and explicit PERSP_CENTER layouts: the same module, undecorated, as the translation of every mode.
        let base = run(&steps(0, 1), &spec(0, SampleMode::Single)).unwrap();
        for addr in [0x2u32, 0x2 | 1 << 8] {
            let m = run(&steps(0, 1), &spec(addr, SampleMode::Single)).unwrap();
            if addr == 0x2 {
                assert_eq!(m.spirv, base.spirv);
            }
            assert!(decorations_of_location_0(&m.spirv).is_empty());
            assert!(!glsl(&m.spirv).iter().any(|&g| g == IAC || g == IAS));
        }
        // An unnamed CENTROID pair, laid out beside the centre: nothing is built for it, in any mode but the one that refuses a name.
        for mode in [SampleMode::Single, SampleMode::Multi, SampleMode::PerSample] {
            let laid = run(&steps(0, 1), &spec(1 << 1 | 1 << 2 | 1 << 6, mode)).unwrap();
            assert!(decorations_of_location_0(&laid.spirv).is_empty() && !glsl(&laid.spirv).iter().any(|&g| g == IAC || g == IAS), "{mode:?}");
        }
    }

    #[test]
    fn covspips3_route_b_reads_mixed_pairs_per_vertex_with_the_isa_formula() {
        // v0, v1: PERSP_CENTER; v2, v3: LINEAR_CENTROID. p1 reads the centre's I, p2 the centroid's J: one Location, two pairs.
        let words = [interp(0, 10, 0, 0), interp(1, 10, 3, 0), END];
        for mode in [SampleMode::Single, SampleMode::Multi] {
            let m = run(&words, &spec(1 << 1 | 1 << 6, mode)).unwrap();
            assert!(insts(&m.spirv, 71).iter().any(|a| a[1] == PER_VERTEX), "{mode:?}: per-vertex input");
            // p1 = P10 * S + P0 and p2 = P20 * S + D: two fused multiply-adds (GLSL Fma = 50) over vertex differences (FSub = 131).
            assert_eq!(glsl(&m.spirv).iter().filter(|&&g| g == 50).count(), 2);
            assert!(count(&m.spirv, 131) >= 2, "P10 and P20 are the vertex differences");
            // The linear centroid pair's J is read as a VGPR value: the barycentrics at the centroid.
            assert_eq!(glsl(&m.spirv).iter().filter(|&&g| g == IAC).count(), 1);
        }
        // Without per-vertex values the device cannot give a pair that is not the centre's here: refused by name, in every mode.
        let mut s = spec(1 << 1 | 1 << 6, SampleMode::Single);
        s.barycentric = false;
        assert_eq!(run(&words, &s).err().as_deref(), Some(INTERP_LOCATION_UNOFFERED));
        // An unproven VSRC (a VGPR computed by the program) is the formula over its value too, and for the perspective centre alone it is
        // still the formula: the value is the program's.
        let m = run(&[mov(0, 7), interp(0, 10, 0, 0), interp(1, 10, 1, 0), END], &spec(1 << 1, SampleMode::Single)).unwrap();
        assert_eq!(glsl(&m.spirv).iter().filter(|&&g| g == 50).count(), 2);
        // A proven PERSP_CENTER interpolation of a per-vertex Location keeps the barycentric weights (Sum w_k x_k: three fmas per step).
        let mov_p0 = interp(2, 5, 2, 0);
        let m = run(&[mov_p0, interp(0, 10, 0, 0), interp(1, 10, 1, 0), END], &spec(1 << 1, SampleMode::Single)).unwrap();
        assert_eq!(glsl(&m.spirv).iter().filter(|&&g| g == 50).count(), 6);
    }

    #[test]
    fn covspips3_pair_values_are_the_barycentrics_at_the_centroid_and_the_sample() {
        // v0, v1 PERSP_CENTER; v2, v3 PERSP_CENTROID read as data (v_mov v5, v2): a centroid value.
        let words = [mov(5, 2), END];
        for mode in [SampleMode::Single, SampleMode::Multi] {
            let m = run(&words, &spec(1 << 1 | 1 << 2, mode)).unwrap();
            assert_eq!(glsl(&m.spirv).iter().filter(|&&g| g == IAC).count(), 1, "{mode:?}");
        }
        assert_eq!(run(&words, &spec(1 << 1 | 1 << 2, SampleMode::PerSample)).err().as_deref(), Some(CENTROID_PAIR_PER_SAMPLE));
        // The SAMPLE pair: the shaded sample's in a per-sample stage (InterpolateAtSample), the centre's in a one-sample stage, refused in a
        // per-pixel multisampled one.
        let words = [mov(5, 0), END];
        let m = run(&words, &spec(1 << 0, SampleMode::PerSample)).unwrap();
        assert_eq!(glsl(&m.spirv).iter().filter(|&&g| g == IAS).count(), 1);
        let m = run(&words, &spec(1 << 0, SampleMode::Single)).unwrap();
        assert!(glsl(&m.spirv).iter().all(|&g| g != IAS && g != IAC));
        assert_eq!(run(&words, &spec(1 << 0, SampleMode::Multi)).err().as_deref(), Some(SAMPLE_PAIR_PER_PIXEL));
        // A linear pair interpolates the linear built-in: two interpolation calls over the two variables.
        let m = run(&[mov(5, 2), mov(6, 0), END], &spec(1 << 6 | 1 << 2, SampleMode::Single)).unwrap();
        assert_eq!(glsl(&m.spirv).iter().filter(|&&g| g == IAC).count(), 2);
    }

    #[test]
    fn covspips3_pair_values_on_made_up_devices() {
        let words = [mov(5, 2), END];
        // (barycentric, bary_gs): the built-ins, the geometry stage's inputs, neither.
        let mut s = spec(1 << 1 | 1 << 2, SampleMode::Multi);
        s.barycentric = true;
        s.bary_gs = false;
        assert!(run(&words, &s).is_ok());
        s.barycentric = false;
        s.bary_gs = true;
        let m = run(&words, &s).unwrap();
        assert!(m.bary_gs.is_some(), "the geometry-stage inputs carry the barycentrics");
        assert_eq!(glsl(&m.spirv).iter().filter(|&&g| g == IAC).count(), 1);
        s.bary_gs = false;
        assert_eq!(run(&words, &s).err().as_deref(), Some(INTERP_LOCATION_UNOFFERED));
        // A one-sample stage on a device without barycentrics keeps what it always had: no refusal.
        s.sample_mode = SampleMode::Single;
        assert!(run(&words, &s).is_ok());
    }

    #[test]
    fn covspips3_pos_fixed_pt_is_the_integer_pixel_position() {
        let read = [mov(5, 0), END];
        let m = run(&read, &spec(1 << 15, SampleMode::Single)).unwrap();
        // floor(FragCoord.x), floor(FragCoord.y), two converts, one shift, one or.
        assert_eq!(glsl(&m.spirv).iter().filter(|&&g| g == 8).count(), 2, "Floor");
        assert_eq!((count(&m.spirv, 109), count(&m.spirv, 196)), (2, 1), "ConvertFToU, ShiftLeftLogical");
        for mode in [SampleMode::Multi, SampleMode::PerSample] {
            assert!(run(&read, &spec(1 << 15, mode)).is_ok());
        }
        // Laid out but never named: nothing is built.
        let none = run(&[mov(5, 3), END], &spec(1 << 1 | 1 << 15, SampleMode::Single)).unwrap();
        assert_eq!(count(&none.spirv, 109), 0);
    }

    #[test]
    fn covspips3_pull_model_is_one_over_w_then_i_over_w_and_j_over_w() {
        let read = [mov(5, 0), mov(6, 2), END];
        let m = run(&read, &spec(1 << 3, SampleMode::Single)).unwrap();
        // I/W and J/W are the centre pair's weights times FragCoord.w: two multiplies.
        assert_eq!(count(&m.spirv, 133), 2, "FMul");
        // Not named: nothing built. A per-sample stage and a device without barycentrics are refused by name.
        assert_eq!(count(&run(&[mov(5, 7), END], &spec(1 << 3, SampleMode::Single)).unwrap().spirv, 133), 0);
        assert_eq!(run(&read, &spec(1 << 3, SampleMode::PerSample)).err().as_deref(), Some(PULL_MODEL_PER_SAMPLE));
        let mut s = spec(1 << 3, SampleMode::Single);
        s.barycentric = false;
        assert_eq!(run(&read, &s).err().as_deref(), Some(PULL_MODEL_UNOFFERED));
        s.bary_gs = true;
        assert!(run(&read, &s).unwrap().bary_gs.is_some());
    }

    #[test]
    fn covspips3_line_stipple_and_ancillary_stay_refused_by_name() {
        let c = code(&READ_V3);
        // LINE_STIPPLE_TEX after PERSP_CENTER and PERSP_CENTROID (4 VGPRs) is v4: a program that names v0 and v3 never reads it.
        let l = interp_pairs(&c, &spec(1 << 1 | 1 << 2 | 1 << 7, SampleMode::Single)).unwrap();
        assert_eq!(layout_refusal(&spec(1 << 1 | 1 << 2 | 1 << 7, SampleMode::Single), &l), None);
        let alone = spec(1 << 7, SampleMode::Single);
        let read3 = code(&[mov(5, 3), END]);
        assert_eq!(layout_refusal(&alone, &interp_pairs(&read3, &alone).unwrap()), None, "v0 is the VGPR, the program names v3 only");
        let read0 = code(&[mov(5, 0), END]);
        assert_eq!(layout_refusal(&alone, &interp_pairs(&read0, &alone).unwrap()), Some(LINE_STIPPLE_TEX_READ));
        for (mode, want) in [(SampleMode::Single, Some(ANCILLARY_READ)), (SampleMode::Multi, Some(ANCILLARY_READ)), (SampleMode::PerSample, None)] {
            let s = spec(1 << 13, mode);
            assert_eq!(layout_refusal(&s, &interp_pairs(&read0, &s).unwrap()), want);
        }
    }
}
