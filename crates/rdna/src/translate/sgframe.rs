//! The guest wave as a window of the subgroup: cross-lane code on the subgroup size the device gives a stage (owner G299, G372).
//!
//! The guest's cross-lane forms (DPP, permlanes, lane reads, lane masks, the LDS lane-address forms) are written for a wave of 32
//! lanes (a wave64 program: 64). A Vulkan stage runs in subgroups of the size the device gives it. This file decides, for one stage,
//! what the translation does about that size ([`SgFrame`]), and holds the helpers the forms use to stay inside their wave.
//!
//! The model. `s` is `SubgroupLocalInvocationId`, `N` the stage's subgroup size, `W` the guest wave size (32, or 64 for a wave64
//! program). The guest wave is a fixed, aligned window of `s`: window size `K = min(W, N)`, guest lane `s & (K - 1)`, window base
//! `B = s & !(K - 1)`, ballot word index `s >> 5`. At `N = 32` the window is the subgroup (`B = 0`, word 0): the frame is
//! [`SgFrame::Exact32`] and no word of the module differs from the translation made before this file existed. Where `N` is 64 or
//! 128 ([`SgFrame::Wide`]) `K = W`, as `N >= 64 >= W`: every shuffle source is `B | lane in the window`, every ballot read takes the
//! window's word or words, and a lane number the form needs (row, bit position, lane 0) is the guest lane.
//!
//! Why one window is a legal guest wave. A vertex or pixel wave is formed by the hardware from any vertices or from whole quads
//! (the guest's own waves are that too); a window of 32 or 64 aligned lanes of a power-of-two subgroup holds whole quads (the
//! translation already relies on quads being `s = 4k..4k+3`; nothing new). A compute wave is the lane identity: the guest thread
//! index is `SubgroupId * R + s`, `R` the required subgroup size (32 for the frame `Exact32`, `N` for `Wide`), so the guest lane is
//! `index & (W - 1)` as before.
//!
//! Sources (specification text as the Vulkan registry's descriptions give it):
//! - `VkPhysicalDeviceSubgroupProperties::subgroupSize`: "the default number of invocations in each subgroup"; Vulkan's "Shader
//!   Execution" and the SubgroupSize built-in: a power of two. `SubgroupLocalInvocationId`: "index of the invocation within the
//!   subgroup", in `[0, SubgroupSize - 1]`. With no required size, no ALLOW_VARYING_SUBGROUP_SIZE flag and SPIR-V below 1.6 the
//!   SubgroupSize is `subgroupSize` (the translator emits SPIR-V 1.3, the runtime never sets ALLOW_VARYING, `shaders.rs
//!   create_stage_full`); with a required size it is that size (`requiredSubgroupSize`).
//! - SPIR-V `OpGroupNonUniformBallot`: the first invocation is the lowest bit of component 0; so for `N <= 128` component `c` holds
//!   lanes `32 c .. 32 c + 31`. `OpGroupNonUniformShuffle`: the result is undefined if `Id` is inactive or is not less than the
//!   group size; `B | x < N` always, and an inactive source is masked by the ballot bit extract (`T::lane_fetch`).
//!
//! Where the size cannot work the form is a named refusal ([`refusal`]): `N < 32` (a 32-lane window would span subgroups, and a
//! pixel or vertex stage has no workgroup memory to join them), `N > 128` (a ballot has four 32-bit components), `N` not a power of
//! two (a broken report). A [`SgFrame::Refused`] frame refuses by a translator warning (a refusal in the native store) at the first
//! guest form ([`T::frame_site`]); a module with no guest form (the engine's own aggregation: marks, ring naming, LOD statistics,
//! right for any group of lanes) is not refused. The old core's lane modes (`sg_waves`, subgroup appends, per lane, lane votes,
//! lockstep off) assume 32-lane subgroups: in any frame but `Exact32` they are a warning, [`refusal::LANE_MODE_NEEDS_32`].
//!
//! Cost. Once per translation: at most four ids per form. Per draw, dispatch or submission: nothing. On the GPU at `N = 32`
//! (`Exact32`): nothing, the module is the same. At `N = 64` or `128`: per cross-lane form, one `OpBitwiseAnd` for the base (the
//! driver folds it with the `SubgroupLocalInvocationId` load, as it folds the other per-form loads) and one `OpBitwiseOr`; ballot
//! reads use `OpVectorExtractDynamic` for the constant extract. A wave64 program at `K = 64` is cheaper than at 32: `v_readlane_b32`
//! and `v_readfirstlane_b32` need no workgroup barriers, store or load.

use super::EmissionHook;
use super::{e, Output, Plan, Spec, R, T};
use crate::Inst;
use crate::seal::{Evaluation, EvaluationPolicy, Off, On};
use rspirv::spirv::Word;

/// What the translation does about the subgroup size of the stage it is made for.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum SgFrame {
    /// The guest wave is the 32-lane subgroup: the stage's subgroups are 32 lanes (the device's default, or a required size). The
    /// module is the one the translator made before frames existed.
    Exact32,
    /// The stage's subgroups have this many lanes (64 or 128): the guest wave is a window of 32 or 64 aligned lanes.
    Wide(u32),
    /// Indexed compute reads use logical lanes in workgroup memory.
    Workgroup,
    /// The size cannot hold a guest wave: the first guest cross-lane form is a warning that names this.
    Refused(&'static str),
}

/// The refusal names of a frame (each is the first word of the translator warning).
pub mod refusal {
    /// A subgroup of fewer than 32 lanes: a guest wave of 32 spans several subgroups.
    pub const SUBGROUP_BELOW_GUEST_WAVE: &str = "subgroup_below_guest_wave";
    /// A subgroup of more than 128 lanes: a ballot is four 32-bit components.
    pub const SUBGROUP_OVER_BALLOT_WIDTH: &str = "subgroup_over_ballot_width";
    /// A subgroup size that is not a power of two (Vulkan: it is one).
    pub const SUBGROUP_NOT_POWER_OF_TWO: &str = "subgroup_size_not_power_of_two";
    /// An old-core lane mode (per subgroup waves, appends, per lane, lane votes, lockstep off) in a frame that is not `Exact32`.
    pub const LANE_MODE_NEEDS_32: &str = "lane_mode_needs_32";
}

impl SgFrame {
    /// The frame of a stage whose subgroups have `n` lanes (`subgroupSize`, or the required size).
    pub fn for_size(n: u32) -> SgFrame {
        match n {
            32 => SgFrame::Exact32,
            n if !n.is_power_of_two() => SgFrame::Refused(refusal::SUBGROUP_NOT_POWER_OF_TWO),
            n if n < 32 => SgFrame::Refused(refusal::SUBGROUP_BELOW_GUEST_WAVE),
            n if n > 128 => SgFrame::Refused(refusal::SUBGROUP_OVER_BALLOT_WIDTH),
            n => SgFrame::Wide(n),
        }
    }

    /// The lanes of the stage's subgroup the translation assumes (a compute stage's required size): 32 except `Wide`.
    pub fn lanes(self) -> u32 {
        match self {
            SgFrame::Wide(n) => n,
            _ => 32,
        }
    }

    #[inline]
    pub(crate) fn refusal(self) -> Option<&'static str> {
        match self {
            Self::Refused(name) => Some(name),
            _ => None,
        }
    }
}

use super::what_if::wave_checks::{FRAME_SITE, LANE_MODE};

const FRAME_WARNING: &str = " needs a guest wave the subgroup cannot hold";

/// `translate` for a stage whose subgroups the device gives `frame` (`Modes::frame`), the subgroup size not told (see
/// [`translate_for_stage`]). `translate` is this with `Exact32`.
pub fn translate_in_frame(code: &[Inst], plan: &Plan, spec: &Spec, frame: SgFrame) -> R<Output> {
    super::translate_with::<false>(code, plan, spec, frame, 0, false, false)
}

/// `translate` for a stage whose subgroups the device gives `frame` and that run in subgroups of `subgroup_lanes` invocations (the
/// device's `subgroupSize`, or the size the stage's pipeline requires; 0: not told). The frame decides the guest wave's window; the
/// size also decides a wave64 lane read the workgroup exchange does not take ([`super::wlane::LaneRead`]), which a frame of
/// `Exact32` cannot tell from a size nobody told. This is the translation every native store build and live decode site makes
/// (`runtime::gpu::offer_modes::translate_stage`).
pub fn translate_for_stage(
    code: &[Inst], plan: &Plan, spec: &Spec, frame: SgFrame, subgroup_lanes: u32, pops_memory_model: bool,
) -> R<Output> {
    super::translate_with::<false>(code, plan, spec, frame, subgroup_lanes, true, pops_memory_model)
}

impl<H: EmissionHook> T<'_, H> {
    /// The guest wave's window in a `Wide` frame: its size `K` (the wave size, 32 or 64). None in the other frames.
    pub(super) fn guest_window(&self) -> Option<u32> {
        match self.frame {
            SgFrame::Wide(_) => Some(if self.spec.wave64 { 64 } else { 32 }),
            _ => None,
        }
    }

    /// The base `B = s & !(k - 1)` of this invocation's window of `k` lanes (`k` a power of two).
    pub(super) fn window_base(&mut self, k: u32) -> R<Word> {
        let s = self.subgroup_lane()?;
        let m = self.u(!(k - 1));
        e(self.b.bitwise_and(self.t.u32, None, s, m))
    }

    /// The subgroup lane `B | j` for `j` in `0..k` of the window of `k` lanes.
    pub(super) fn in_window(&mut self, k: u32, j: Word) -> R<Word> {
        let base = self.window_base(k)?;
        e(self.b.bitwise_or(self.t.u32, None, base, j))
    }

    /// The guest lane of this invocation in a `Wide` frame: `s & (k - 1)`.
    pub(super) fn window_lane(&mut self, k: u32) -> R<Word> {
        let s = self.subgroup_lane()?;
        let m = self.u(k - 1);
        e(self.b.bitwise_and(self.t.u32, None, s, m))
    }

    /// Component `c` of a ballot, `c` a 32-bit word index known at run time (`OpVectorExtractDynamic`).
    pub(super) fn ballot_component(&mut self, ballot: Word, c: Word) -> R<Word> {
        e(self.b.vector_extract_dynamic(self.t.u32, None, ballot, c))
    }

    /// The ballot words of this invocation's window of `k` lanes (32 or 64), as `(lo, hi)` (`hi` is 0 for 32): the components `s >> 5`
    /// (and the next for 64, from the even one). One ballot component is lanes `32 c .. 32 c + 31` (SPIR-V `OpGroupNonUniformBallot`).
    pub(super) fn window_mask(&mut self, ballot: Word, k: u32) -> R<(Word, Word)> {
        let u = self.t.u32;
        let s = self.subgroup_lane()?;
        let five = self.u(5);
        let g = e(self.b.shift_right_logical(u, None, s, five))?;
        if k == 32 {
            let lo = self.ballot_component(ballot, g)?;
            return Ok((lo, self.u(0)));
        }
        let even = self.u(!1u32);
        let g0 = e(self.b.bitwise_and(u, None, g, even))?;
        let one = self.u(1);
        let g1 = e(self.b.bitwise_or(u, None, g0, one))?;
        let lo = self.ballot_component(ballot, g0)?;
        let hi = self.ballot_component(ballot, g1)?;
        Ok((lo, hi))
    }

    /// A guest cross-lane form at `pc` (what it is, for the name): where the frame is `Refused` the translation warns, naming the
    /// refusal first. A warning is a refusal in the native store.
    pub(super) fn frame_site(&mut self, pc: u32, what: &str) {
        let refusal = self.sealed_lowering(FRAME_SITE.id, Some(pc), self.frame, frame_refusal::<Off>, frame_refusal::<On>);
        if let Some(name) = refusal {
            self.warn(format!("{name}: {pc:#x}: {what}{FRAME_WARNING}"));
        }
    }
}

#[inline]
fn frame_refusal<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, frame: SgFrame) -> Option<&'static str> {
    match frame.refusal() {
        Some(name) => crate::decide!(P, evaluation, "wave.frame.fail", Some(name)),
        None => crate::decide!(P, evaluation, "wave.frame.pass", None),
    }
}

#[inline]
fn lane_mode_refusal<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, (frame, sg_waves, sg_used, spec): (SgFrame, bool, bool, &Spec),
) -> Option<&'static str> {
    if frame == SgFrame::Exact32 {
        return crate::decide!(P, evaluation, "wave.lane_mode.exact", None);
    }
    match lane_mode(sg_waves, sg_used, spec) {
        Some(mode) => crate::decide!(P, evaluation, "wave.lane_mode.fail", Some(mode)),
        None => crate::decide!(P, evaluation, "wave.lane_mode.none", None),
    }
}

/// An old-core lane mode in use (they assume 32-lane subgroups, and none is set by the native store): a warning where the frame is
/// not `Exact32`.
pub(super) fn note_lane_modes<H: EmissionHook>(tr: &mut T<'_, H>) {
    let sg_used = tr.frame != SgFrame::Exact32
        && !(tr.sg.leaders.is_empty() && tr.sg.ballots.is_empty() && tr.sg.results.is_empty()
             && tr.sg.ranks.is_empty() && tr.sg.lane0.is_empty());
    let refusal = tr.sealed_lowering(LANE_MODE.id, None, (tr.frame, tr.sg_waves, sg_used, tr.spec),
        lane_mode_refusal::<Off>, lane_mode_refusal::<On>);
    if let Some(mode) = refusal {
        tr.warn(format!("{}: {mode} is written for 32-lane subgroups", refusal::LANE_MODE_NEEDS_32));
    }
}

#[inline]
pub(super) fn lane_mode(sg_waves: bool, sg_used: bool, spec: &Spec) -> Option<&'static str> {
    if sg_waves {
        Some("subgroup waves")
    } else if sg_used {
        Some("subgroup appends")
    } else if spec.per_lane {
        Some("per lane")
    } else if spec.lane_votes {
        Some("lane votes")
    } else if spec.lockstep_off {
        Some("lockstep off")
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{cs_spec, ps_spec};
    use super::*;
    use crate::Enc;
    use rspirv::dr::{Module, Operand as O};
    use rspirv::spirv::{self, Op};
    use std::collections::HashMap;

    // ---- a small assembler (the decoder's own table gives the opcodes) ----

    fn op(enc: Enc, name: &str) -> u32 {
        let (base, shift, count) = match enc {
            Enc::Vop1 => (0x7E00_0000u32, 9, 256u32),
            Enc::Vop2 => (0, 25, 64),
            Enc::Vopc => (0x7C00_0000, 17, 256),
            Enc::Vop3 => (0xD400_0000, 16, 1024),
            Enc::Ds => (0xD800_0000, 18, 256),
            _ => panic!("no template"),
        };
        (0..count)
            .find(|&o| crate::decode(&[base | (o << shift), 0, 0], 0).is_ok_and(|i| i.enc == enc && i.name() == Some(name)))
            .unwrap_or_else(|| panic!("opcode {name} not found"))
    }
    fn vop2_dpp(name: &str, vdst: u32, dsrc: u32, vsrc1: u32, ctrl: u32, bc: u32, fi: u32, bank: u32, row: u32) -> Vec<u32> {
        vec![op(Enc::Vop2, name) << 25 | vdst << 17 | (vsrc1 & 0xFF) << 9 | 250, dsrc | ctrl << 8 | fi << 18 | bc << 19 | bank << 24 | row << 28]
    }
    fn vop2_dpp8(name: &str, vdst: u32, dsrc: u32, vsrc1: u32, sel: u32) -> Vec<u32> {
        vec![op(Enc::Vop2, name) << 25 | vdst << 17 | (vsrc1 & 0xFF) << 9 | 233, dsrc | sel << 8]
    }
    fn vop1(name: &str, vdst: u32, src0: u32) -> Vec<u32> {
        vec![0x7E00_0000 | vdst << 17 | op(Enc::Vop1, name) << 9 | src0]
    }
    fn vopc(name: &str, src0: u32, vsrc1: u32) -> Vec<u32> {
        vec![0x7C00_0000 | op(Enc::Vopc, name) << 17 | (vsrc1 & 0xFF) << 9 | src0]
    }
    fn vop3(name: &str, vdst: u32, s0: u32, s1: u32, s2: u32, opsel: u32) -> Vec<u32> {
        vec![0xD400_0000 | op(Enc::Vop3, name) << 16 | opsel << 11 | vdst, s0 | s1 << 9 | s2 << 18]
    }
    fn ds(name: &str, addr: u32, d0: u32, vdst: u32, off0: u32, off1: u32) -> Vec<u32> {
        vec![0xD800_0000 | op(Enc::Ds, name) << 18 | off1 << 8 | off0, addr | d0 << 8 | vdst << 24]
    }
    const V1: u32 = 257;
    const NEG1: u32 = 193;
    const ZERO: u32 = 128;
    const fn k(n: u32) -> u32 {
        128 + n
    }

    /// The forms of the guest's cross-lane code whose source lane is a function of the lane alone, with the window their lanes read
    /// inside (32 or the wave, `None`: the wave), as one-form programs.
    fn lane_forms() -> Vec<(String, Vec<u32>, Option<u32>)> {
        let mut out = Vec::new();
        for (n, ctrl) in [("quad_perm", 0x1B), ("row_shl", 0x103), ("row_shr", 0x111), ("row_ror", 0x123), ("row_mirror", 0x140), ("row_half_mirror", 0x141), ("row_share", 0x153), ("row_xmask", 0x165)] {
            out.push((format!("dpp16 {n}"), vop2_dpp("v_or_b32", 2, 1, 1, ctrl, 0, 0, 0xF, 0xF), None));
        }
        out.push(("dpp16 row_shr fi bc".into(), vop2_dpp("v_or_b32", 2, 1, 1, 0x112, 1, 1, 0xF, 0xF), None));
        out.push(("dpp16 row_mask".into(), vop2_dpp("v_or_b32", 2, 1, 1, 0x1B, 0, 0, 0x3, 0x5), None));
        out.push(("dpp8".into(), vop2_dpp8("v_or_b32", 2, 1, 1, 0x00FA_C688), None));
        out.push(("permlane16".into(), vop3("v_permlane16_b32", 2, V1, NEG1, NEG1, 0), None));
        out.push(("permlanex16".into(), vop3("v_permlanex16_b32", 2, V1, NEG1, NEG1, 0), None));
        for (n, off) in [("and_or_xor", 0x041F), ("quad", 0x8000 | 0x1B), ("rotate", 0xC000 | 3 << 5), ("fft", 0xE000 | 0x7)] {
            out.push((format!("ds_swizzle {n}"), ds("ds_swizzle_b32", 1, 1, 2, off & 0xFF, off >> 8 & 0xFF), Some(32)));
        }
        out
    }

    /// Forms with no per-lane source shuffle to compare, or whose source lane depends on a ballot or a lane number.
    fn other_forms() -> Vec<(&'static str, Vec<u32>)> {
        vec![
            ("readlane const 37", vop3("v_readlane_b32_e64", 28, V1, k(37), 0, 0)),
            ("readlane sgpr", vop3("v_readlane_b32_e64", 28, V1, 2, 0, 0)),
            ("readfirstlane", vop1("v_readfirstlane_b32", 28, V1)),
            ("writelane const", vop3("v_writelane_b32_e64", 2, 4, k(7), 0, 0)),
            ("writelane sgpr", vop3("v_writelane_b32_e64", 2, 4, 6, 0, 0)),
            ("mbcnt lo", vop3("v_mbcnt_lo_u32_b32", 3, NEG1, ZERO, 0, 0)),
            ("mbcnt hi", vop3("v_mbcnt_hi_u32_b32_e64", 3, NEG1, ZERO, 0, 0)),
            ("v_cmp to sgpr", vopc("v_cmp_lt_u32", k(5), 1)),
            ("ds_bpermute", ds("ds_bpermute_b32", 1, 1, 2, 4, 0)),
            ("ds_permute", ds("ds_permute_b32", 1, 1, 2, 0, 0)),
        ]
    }

    fn program(form: &[u32]) -> Vec<crate::Inst> {
        let mut w = form.to_vec();
        w.push(0xBF81_0000);
        crate::decode_program(&w).unwrap()
    }

    /// Compute (identity numbering, one row of 128 threads) or fragment, wave32 or wave64.
    #[derive(Clone, Copy, Debug)]
    struct Cfg {
        compute: bool,
        wave64: bool,
        threads: u32,
    }

    fn spec(c: Cfg) -> Spec {
        let mut s = if c.compute { cs_spec([c.threads, 1, 1]) } else { ps_spec(&[]) };
        s.wave64 = c.wave64;
        s.lane_identity = c.compute;
        s
    }

    fn translated(form: &[u32], c: Cfg, frame: Option<SgFrame>) -> Output {
        let code = program(form);
        let plan = crate::analysis::analyze(&code, 2, 0);
        let spec = spec(c);
        let r = match frame {
            Some(f) => translate_in_frame(&code, &plan, &spec, f),
            None => super::super::translate(&code, &plan, &spec),
        };
        r.unwrap()
    }

    // ---- a small evaluator of the module for one invocation `s` ----

    #[derive(Clone, Copy, Debug)]
    enum Val {
        U(u32),
        V([u32; 4]),
    }

    #[derive(Default, Debug)]
    struct Trace {
        /// The `Id` of every `OpGroupNonUniformShuffle`, in order (None: not a function of the lane).
        shuffles: Vec<Option<u32>>,
        /// The index of every `OpVectorExtractDynamic` (the ballot words read).
        ballot_words: Vec<Option<u32>>,
        /// The value of every store that is a function of the lane.
        stores: Vec<u32>,
        barriers: usize,
    }

    fn eval(m: &Module, s: u32, ballot: [u32; 4]) -> Trace {
        let var_of = |b: spirv::BuiltIn| {
            m.annotations.iter().find_map(|a| {
                (a.class.opcode == Op::Decorate && a.operands.iter().any(|o| matches!(o, O::BuiltIn(x) if *x == b))).then(|| match a.operands[0] {
                    O::IdRef(i) => i,
                    _ => 0,
                })
            })
        };
        let lane_var = var_of(spirv::BuiltIn::SubgroupLocalInvocationId).unwrap_or(0);
        let sg_var = var_of(spirv::BuiltIn::SubgroupId).unwrap_or(0);
        let mut val: HashMap<Word, Val> = HashMap::new();
        let mut mem: HashMap<Word, Val> = HashMap::new();
        let mut t = Trace::default();
        let id = |o: &O| match o {
            O::IdRef(i) | O::IdScope(i) | O::IdMemorySemantics(i) => *i,
            other => panic!("{other:?}"),
        };
        let body = m.functions.iter().flat_map(|f| f.blocks.iter()).flat_map(|b| b.instructions.iter());
        for ins in m.types_global_values.iter().chain(body) {
            let get = |val: &HashMap<Word, Val>, o: &O| -> Option<u32> {
                match val.get(&id(o)) {
                    Some(Val::U(v)) => Some(*v),
                    _ => None,
                }
            };
            let bin = |f: &dyn Fn(u32, u32) -> u32| -> Option<Val> {
                let (a, b) = (get(&val, &ins.operands[0])?, get(&val, &ins.operands[1])?);
                Some(Val::U(f(a, b)))
            };
            let cmp = |f: &dyn Fn(u32, u32) -> bool| bin(&|a, b| u32::from(f(a, b)));
            let v: Option<Val> = match ins.class.opcode {
                Op::Constant => match ins.operands.first() {
                    Some(O::LiteralBit32(v)) => Some(Val::U(*v)),
                    _ => None,
                },
                Op::ConstantTrue => Some(Val::U(1)),
                Op::ConstantFalse => Some(Val::U(0)),
                Op::Load => {
                    let p = id(&ins.operands[0]);
                    if p == lane_var {
                        Some(Val::U(s))
                    } else if p == sg_var {
                        Some(Val::U(0))
                    } else {
                        mem.get(&p).copied()
                    }
                }
                Op::Store => {
                    let p = id(&ins.operands[0]);
                    if let Some(v) = val.get(&id(&ins.operands[1])) {
                        mem.insert(p, *v);
                        if let Val::U(x) = v {
                            t.stores.push(*x);
                        }
                    }
                    None
                }
                Op::IAdd => bin(&|a, b| a.wrapping_add(b)),
                Op::ISub => bin(&|a, b| a.wrapping_sub(b)),
                Op::IMul => bin(&|a, b| a.wrapping_mul(b)),
                Op::BitwiseAnd => bin(&|a, b| a & b),
                Op::BitwiseOr => bin(&|a, b| a | b),
                Op::BitwiseXor => bin(&|a, b| a ^ b),
                Op::ShiftRightLogical => bin(&|a, b| a.checked_shr(b).unwrap_or(0)),
                Op::ShiftLeftLogical => bin(&|a, b| a.checked_shl(b).unwrap_or(0)),
                Op::UGreaterThanEqual => cmp(&|a, b| a >= b),
                Op::UGreaterThan => cmp(&|a, b| a > b),
                Op::ULessThan => cmp(&|a, b| a < b),
                Op::ULessThanEqual => cmp(&|a, b| a <= b),
                Op::IEqual => cmp(&|a, b| a == b),
                Op::INotEqual => cmp(&|a, b| a != b),
                Op::LogicalAnd => bin(&|a, b| a & b),
                Op::LogicalOr => bin(&|a, b| a | b),
                Op::Not => get(&val, &ins.operands[0]).map(|a| Val::U(!a)),
                Op::LogicalNot => get(&val, &ins.operands[0]).map(|a| Val::U(a ^ 1)),
                Op::BitCount => get(&val, &ins.operands[0]).map(|a| Val::U(a.count_ones())),
                Op::Bitcast => val.get(&id(&ins.operands[0])).copied(),
                // (A select of an unknown condition takes its true side: the lane is active.)
                Op::Select => match get(&val, &ins.operands[0]) {
                    Some(0) => val.get(&id(&ins.operands[2])).copied(),
                    _ => val.get(&id(&ins.operands[1])).copied(),
                },
                Op::GroupNonUniformBallot => Some(Val::V(ballot)),
                Op::CompositeExtract => match (val.get(&id(&ins.operands[0])), ins.operands.get(1)) {
                    (Some(Val::V(v)), Some(O::LiteralBit32(i))) => Some(Val::U(v[*i as usize])),
                    _ => None,
                },
                Op::VectorExtractDynamic => {
                    let i = get(&val, &ins.operands[1]);
                    t.ballot_words.push(i);
                    match (val.get(&id(&ins.operands[0])), i) {
                        (Some(Val::V(v)), Some(i)) => Some(Val::U(v[(i & 3) as usize])),
                        _ => None,
                    }
                }
                Op::GroupNonUniformShuffle => {
                    t.shuffles.push(get(&val, &ins.operands[2]));
                    None
                }
                Op::ControlBarrier => {
                    t.barriers += 1;
                    None
                }
                Op::ExtInst => match (&ins.operands[1], get(&val, &ins.operands[2])) {
                    // GLSL.std.450 FindILsb (73) and FindUMsb (75).
                    (O::LiteralExtInstInteger(73), Some(a)) => Some(Val::U(if a == 0 { u32::MAX } else { a.trailing_zeros() })),
                    (O::LiteralExtInstInteger(75), Some(a)) => Some(Val::U(if a == 0 { u32::MAX } else { 31 - a.leading_zeros() })),
                    _ => None,
                },
                _ => None,
            };
            if let (Some(r), Some(v)) = (ins.result_id, v) {
                val.insert(r, v);
            }
        }
        t
    }

    fn load(o: &Output) -> Module {
        rspirv::dr::load_words(&o.spirv).expect("a module")
    }

    /// The ballot every `OpGroupNonUniformBallot` gives in the evaluator: a distinct pattern in each component, so a read of the wrong
    /// component is seen.
    const BALLOT: [u32; 4] = [0xFFFF_0000, 0x0000_0C00, 0, 0x4000_0000];

    fn cfgs() -> Vec<Cfg> {
        let mut v = Vec::new();
        for compute in [true, false] {
            for wave64 in [false, true] {
                v.push(Cfg { compute, wave64, threads: 128 });
            }
        }
        v
    }

    /// (h) Must change nothing: every form, in the 32-lane frame, is the translation `translate` makes (the same words, no extra id), in
    /// every configuration, and its module has no dynamic ballot read.
    #[test]
    fn the_32_lane_frame_is_the_translation_as_it_was() {
        let forms: Vec<Vec<u32>> = lane_forms().into_iter().map(|f| f.1).chain(other_forms().into_iter().map(|f| f.1)).collect();
        assert!(forms.len() >= 20, "{}", forms.len());
        for c in cfgs() {
            for f in &forms {
                let (a, b) = (translated(f, c, None), translated(f, c, Some(SgFrame::Exact32)));
                assert_eq!(a.spirv, b.spirv, "{c:?}");
                assert_eq!(a.warnings, b.warnings);
                assert!(!load(&a).functions.iter().flat_map(|f| f.blocks.iter()).flat_map(|b| b.instructions.iter()).any(|i| i.class.opcode == Op::VectorExtractDynamic));
            }
        }
    }

    #[test]
    fn a_frame_is_made_from_the_size_the_device_gives() {
        assert_eq!(SgFrame::for_size(32), SgFrame::Exact32);
        assert_eq!((SgFrame::for_size(64), SgFrame::for_size(128)), (SgFrame::Wide(64), SgFrame::Wide(128)));
        assert_eq!(SgFrame::for_size(16), SgFrame::Refused(refusal::SUBGROUP_BELOW_GUEST_WAVE));
        assert_eq!(SgFrame::for_size(4), SgFrame::Refused(refusal::SUBGROUP_BELOW_GUEST_WAVE));
        assert_eq!(SgFrame::for_size(256), SgFrame::Refused(refusal::SUBGROUP_OVER_BALLOT_WIDTH));
        assert_eq!(SgFrame::for_size(48), SgFrame::Refused(refusal::SUBGROUP_NOT_POWER_OF_TWO));
        assert_eq!(SgFrame::for_size(0), SgFrame::Refused(refusal::SUBGROUP_NOT_POWER_OF_TWO));
        assert_eq!((SgFrame::Exact32.lanes(), SgFrame::Wide(128).lanes()), (32, 128));
    }

    /// (i) The window proof. Every source lane of every shuffle, at every lane `s` of a 64 and a 128 lane subgroup, is in the window of
    /// `s` (32 lanes for the LDS lane-address forms, the wave for the rest), and is the window's base plus the lane the 32-lane frame
    /// reads for the window's lane (the forms' own lane arithmetic, proved there against the guide); the ballots read are the window's.
    #[test]
    fn every_shuffle_source_is_inside_the_window_of_the_invocation() {
        for c in cfgs() {
            let wave = if c.wave64 { 64 } else { 32 };
            for n in [64u32, 128] {
                for (name, form, window) in lane_forms() {
                    let k = window.unwrap_or(wave);
                    let old = load(&translated(&form, c, None));
                    let wide = load(&translated(&form, c, Some(SgFrame::Wide(n))));
                    for s in 0..n {
                        let (base, gl) = (s & !(k - 1), s & (k - 1));
                        let w = eval(&wide, s, BALLOT);
                        let o = eval(&old, gl, BALLOT);
                        assert!(!w.shuffles.is_empty(), "{name} {c:?}: a shuffle");
                        for (j, id) in w.shuffles.iter().enumerate() {
                            let id = id.unwrap_or_else(|| panic!("{name} {c:?} s={s}: shuffle {j} is not a function of the lane"));
                            assert_eq!(id / k, s / k, "{name} {c:?} N={n} s={s}: source {id} is outside the window");
                            // The forms whose source depends on the ballot are checked below; the others against the 32-lane frame.
                            if let Some(Some(old_id)) = o.shuffles.get(j) {
                                assert_eq!(id, base + old_id, "{name} {c:?} N={n} s={s}");
                            }
                        }
                        // The ballot words read are the window's: word `s >> 5`.
                        for wd in &w.ballot_words {
                            assert_eq!(*wd, Some(s >> 5), "{name} {c:?} s={s}");
                        }
                    }
                }
            }
        }
    }

    /// (i, continued) The forms with a lane number, a ballot or a lane operand, against the guide's definition of each.
    #[test]
    fn lane_reads_masks_and_first_lane_follow_the_guide_inside_the_window() {
        for c in cfgs() {
            let wave = if c.wave64 { 64 } else { 32 };
            for n in [64u32, 128] {
                let frame = SgFrame::Wide(n);
                // v_readlane_b32 (12.12): "Lane is S1 % (32 if wave32, 64 if wave64)": one shuffle of the window's lane.
                let rl = load(&translated(&vop3("v_readlane_b32_e64", 28, V1, k(37), 0, 0), c, Some(frame)));
                // v_readfirstlane_b32 (12.8): the first set EXEC lane of the wave, lane 0 if EXEC is 0; the ballot model holds BALLOT in
                // every ballot, so the first set bit of the window's words.
                let rf = load(&translated(&vop1("v_readfirstlane_b32", 28, V1), c, Some(frame)));
                // v_mbcnt_lo / hi (12.12): the count of the set bits of the mask below this lane, in lanes 0..31 / 32..63 of the wave.
                let lo = load(&translated(&vop3("v_mbcnt_lo_u32_b32", 3, NEG1, ZERO, 0, 0), c, Some(frame)));
                let hi = load(&translated(&vop3("v_mbcnt_hi_u32_b32_e64", 3, NEG1, ZERO, 0, 0), c, Some(frame)));
                for s in 0..n {
                    let (base, gl) = (s & !(wave - 1), s & (wave - 1));
                    let t = eval(&rl, s, BALLOT);
                    assert_eq!(t.shuffles.first().copied().flatten(), Some(base + 37 % wave), "readlane {c:?} N={n} s={s}");
                    let t = eval(&rf, s, BALLOT);
                    let words: Vec<u32> = (0..wave / 32).map(|i| BALLOT[(base / 32 + i) as usize]).collect();
                    let first = words.iter().enumerate().find(|(_, w)| **w != 0).map_or(0, |(i, w)| i as u32 * 32 + w.trailing_zeros());
                    assert_eq!(t.shuffles.first().copied().flatten(), Some(base + first), "readfirstlane {c:?} N={n} s={s}");
                    let expect_lo = gl.min(32);
                    let expect_hi = gl.saturating_sub(32);
                    assert_eq!(eval(&lo, s, BALLOT).stores.last().copied(), Some(expect_lo), "mbcnt_lo {c:?} N={n} s={s}");
                    assert_eq!(eval(&hi, s, BALLOT).stores.last().copied(), Some(expect_hi), "mbcnt_hi {c:?} N={n} s={s}");
                }
            }
        }
    }

    /// (i, continued) A permute, whose source depends on five ballots, stays in its 32-lane window and reads the window's ballot word.
    #[test]
    fn the_forward_permute_reads_the_ballot_word_and_the_lanes_of_its_window() {
        for c in cfgs().into_iter().filter(|c| c.compute) {
            for n in [64u32, 128] {
                let m = load(&translated(&ds("ds_permute_b32", 1, 1, 2, 0, 0), c, Some(SgFrame::Wide(n))));
                for s in 0..n {
                    let t = eval(&m, s, BALLOT);
                    assert_eq!(t.ballot_words.len(), 6, "an active-lane ballot and one per index bit");
                    assert!(t.ballot_words.iter().all(|w| *w == Some(s >> 5)));
                    assert!(t.shuffles.iter().all(|id| id.is_some_and(|id| id >> 5 == s >> 5)), "{:?}", t.shuffles);
                }
            }
        }
    }

    /// (j) A wave64 lane read in a wide frame is one shuffle: no workgroup barrier (the 32-lane frame exchanges through workgroup memory).
    #[test]
    fn a_wave64_lane_read_in_a_wide_frame_needs_no_workgroup_exchange() {
        let c = Cfg { compute: true, wave64: true, threads: 128 };
        for form in [vop3("v_readlane_b32_e64", 28, V1, k(37), 0, 0), vop1("v_readfirstlane_b32", 28, V1)] {
            let barriers = |o: &Output| eval(&load(o), 0, BALLOT).barriers;
            assert!(barriers(&translated(&form, c, Some(SgFrame::Exact32))) > 0);
            for n in [64, 128] {
                let o = translated(&form, c, Some(SgFrame::Wide(n)));
                assert_eq!(barriers(&o), 0);
                assert!(o.warnings.is_empty(), "{:?}", o.warnings);
            }
        }
    }

    /// (k) A refused frame: the first guest form is a warning that names the refusal and the form; a module with no guest form is not
    /// refused, and the old core's lane modes are `lane_mode_needs_32` in any frame but the 32-lane one.
    #[test]
    fn a_refused_frame_names_itself_at_the_first_guest_form() {
        for (frame, name) in [
            (SgFrame::for_size(16), "subgroup_below_guest_wave"),
            (SgFrame::for_size(256), "subgroup_over_ballot_width"),
            (SgFrame::for_size(48), "subgroup_size_not_power_of_two"),
        ] {
            for c in cfgs() {
                for (what, form) in [
                    ("DPP", vop2_dpp("v_or_b32", 2, 1, 1, 0x1B, 0, 0, 0xF, 0xF)),
                    ("a lane read", vop3("v_readlane_b32_e64", 28, V1, k(3), 0, 0)),
                    ("a first-lane read", vop1("v_readfirstlane_b32", 28, V1)),
                    ("ds_swizzle_b32", ds("ds_swizzle_b32", 1, 1, 2, 0x1F, 0x4)),
                    ("ds_bpermute_b32", ds("ds_bpermute_b32", 1, 1, 2, 0, 0)),
                    ("a guest lane number", vop3("v_mbcnt_lo_u32_b32", 3, NEG1, ZERO, 0, 0)),
                ] {
                    let o = translated(&form, c, Some(frame));
                    // (A compute stage numbers its lanes by the group's index, not the subgroup's: no subgroup operation to refuse.)
                    if what == "a guest lane number" && c.compute {
                        continue;
                    }
                    assert!(o.warnings.iter().any(|w| w.starts_with(&format!("{name}: ")) && w.contains(what)), "{what} {c:?}: {:?}", o.warnings);
                }
                // No guest form: no refusal.
                let plain = translated(&vop1("v_mov_b32", 2, k(5)), c, Some(frame));
                assert!(plain.warnings.is_empty(), "{:?}", plain.warnings);
            }
        }
    }

    #[test]
    fn an_old_core_lane_mode_needs_32_lane_subgroups() {
        let code = program(&vop1("v_mov_b32", 2, k(5)));
        let plan = crate::analysis::analyze(&code, 2, 0);
        for (frame, warned) in [(SgFrame::Exact32, false), (SgFrame::Wide(64), true), (SgFrame::Wide(128), true)] {
            let mut s = spec(Cfg { compute: true, wave64: false, threads: 128 });
            s.per_lane = true;
            let w = translate_in_frame(&code, &plan, &s, frame).unwrap().warnings;
            assert_eq!(w.iter().any(|x| x.starts_with("lane_mode_needs_32: per lane")), warned, "{frame:?}: {w:?}");
        }
    }
}
