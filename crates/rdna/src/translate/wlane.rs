//! The lane `v_writelane_b32` writes.
//!
//! RDNA2 ISA, 12.12 VOP3A & VOP3B Instructions, opcode 865 (`V_WRITELANE_B32`): "Lane is S1 % (32 if wave32, 64 if wave64)."
//! The lane select is taken modulo the program's wave size, so a wave32 program's lane operand 32 to 63 writes lane 0 to 31
//! and a wave64 program's lane operand is taken modulo 64. The wave size is the program's own (`Spec::wave64`), not a fixed 64.
//!
//! `v_readlane_b32` takes its lane the same way: RDNA2 ISA, opcode 864 (`V_READLANE_B32`): "Lane is S1 % (32 if wave32, 64 if wave64)."
//! with the pseudocode `VMEM[S0_ADDR][S1[4:0]]` for wave32 and `VMEM[S0_ADDR][S1[5:0]]` for wave64. The lane operations that take a
//! lane select are `v_readlane_b32` and `v_writelane_b32` (both reduce S1 here), `v_readfirstlane_b32` (no lane select), the DPP
//! controls and `v_permlane16_b32` / `v_permlanex16_b32` (fixed controls and 4-bit selects inside a row, no wave-size modulo) and the
//! `ds_swizzle_b32` / `ds_bpermute_b32` / `ds_permute_b32` lane exchanges (an address or an offset, in `mem.rs`).
//!
//! The spill slots (`lane_slots`: one function variable per `(vgpr, lane)` a constant-lane `v_writelane_b32` writes, read back by a
//! constant-lane `v_readlane_b32`) are keyed by the raw lane operand. In a wave32 program the operands 1 and 33 are the same hardware
//! lane, so a write goes to every slot of that hardware lane and a read takes the slot of its own operand or else the lowest one.
//!
//! A wave64 `v_readlane_b32` that cannot take the workgroup exchange ([`LaneRead`]): the exchange path (shared memory, compute in a uniform block)
//! reads any of the 64 lanes; outside it a read is by subgroup shuffle, and a subgroup of fewer than 64 invocations holds only the lanes it holds
//! (Vulkan, SubgroupLocalInvocationId: "index of the invocation within the subgroup", in [0, SubgroupSize-1]; SubgroupSize is the device's
//! `subgroupSize` or the required size). So the read is decided by the number of invocations the stage's subgroup has, as the device reports it
//! (`translate_for_stage`, `offer_modes::Modes::stage_lanes`; a made-up report in the tests). The sizes the guest wave fits in (64 and 128
//! lanes, `sgframe::SgFrame::Wide`) never reach this route: the frame holds the wave as a window of the subgroup and reads it by one shuffle
//! (`T::wave_read`, `T::wave_read_first`), in any stage. What reaches it is a frame of `Exact32` or a refused one: a subgroup of exactly 32
//! lanes cannot read lanes 32 to 63 and the read is refused by name (`wave64_lane_read_unexchanged`); a size no wave fits in (below 32, above
//! 128, not a power of two) was already named by the frame at this form, and is not named a second time; a compute stage with no required size
//! on a wider default (frame `Exact32`, 64 lanes or more told) is refused too (`wave64_lane_read_unexchanged` at 64,
//! `wave64_lane_read_subgroup_over_64` above). Not told
//! (0): the translation every caller had before, the named warning `wave64 lane read within the 32-lane subgroup`, which the native store
//! already treats as a refusal.
//!
//! Cost: none per frame beyond what the instruction already costs. A constant lane (an inline constant 0 to 64) is reduced at
//! translation time; a lane in an SGPR adds the one AND the translator already emitted, with a mask of 31 or 63 instead of 63.

use super::EmissionHook;
use super::{e, SgFrame, Stage, R, T};
use crate::Inst;
use rspirv::spirv::Word;

/// The hardware lane `v_writelane_b32` writes for a lane select `s1` in a wave of 32 (`wave64` false) or 64 lanes.
pub(super) fn writelane_lane(s1: u32, wave64: bool) -> u32 {
    s1 & writelane_mask(wave64)
}

/// The hardware lane `v_readlane_b32` reads for a lane select `s1` (RDNA2 ISA V_READLANE_B32: `S1 % wave size`).
pub(super) fn readlane_lane(s1: u32, wave64: bool) -> u32 {
    writelane_lane(s1, wave64)
}

/// The slots of `lane_slots` that hold hardware lane `lane_op % wave size` of VGPR `vgpr`, ordered by their raw lane operand (so the
/// order, and the SPIR-V, does not depend on the hash map). Compile time only: a program with no constant-lane write has none.
pub(super) fn lane_slots_of(slots: &crate::HashMap<(u32, u32), u32>, vgpr: u32, lane_op: u32, wave64: bool) -> Vec<(u32, u32)> {
    let lane = writelane_lane(lane_op, wave64);
    let mut v: Vec<(u32, u32)> = slots.iter().filter(|((g, l), _)| *g == vgpr && writelane_lane(*l, wave64) == lane).map(|((_, l), &var)| (*l, var)).collect();
    v.sort_unstable();
    v
}

/// The slot a constant-lane `v_readlane_b32` of `(vgpr, lane_op)` loads: the slot of its own operand when there is one (a read of a lane
/// below the wave size is as it was), else the lowest raw operand of the same hardware lane.
pub(super) fn read_slot(slots: &crate::HashMap<(u32, u32), u32>, vgpr: u32, lane_op: u32, wave64: bool) -> Option<u32> {
    if let Some(&var) = slots.get(&(vgpr, lane_op)) {
        return Some(var);
    }
    lane_slots_of(slots, vgpr, lane_op, wave64).first().map(|&(_, var)| var)
}

/// The mask that takes a lane select modulo the wave size (32 or 64, a power of two).
pub(super) fn writelane_mask(wave64: bool) -> u32 {
    if wave64 {
        63
    } else {
        31
    }
}

/// How a wave64 `v_readlane_b32` that is not taken by the workgroup exchange reads its lane, from the subgroup the stage runs in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LaneRead {
    /// A subgroup shuffle of the lane masked with `mask` (31: a wave32 program; 63: a 64-lane wave in a 64-lane subgroup, or subgroup waves).
    Subgroup { mask: u32 },
    /// The shuffle of lane & 31 as before, with the warning `wave64 lane read within the 32-lane subgroup` (the subgroup size was not told).
    Within32,
    /// Refused by name: the warning carries the name, the native store refuses on any warning.
    Refused(&'static str),
}

/// The refusal of a wave64 lane read on a subgroup of fewer than 64 invocations (or a compute stage with no exchange).
pub(super) const UNEXCHANGED: &str = "wave64_lane_read_unexchanged";
/// The refusal of a wave64 lane read on a subgroup of more than 64 invocations (it holds several 64-lane windows; none is chosen here).
pub(super) const OVER_64: &str = "wave64_lane_read_subgroup_over_64";
pub(super) const WITHIN_32_WARNING: &str = "wave64 lane read within the 32-lane subgroup";
pub(super) const UNEXCHANGED_WARNING: &str = "a wave64 lane read outside the workgroup exchange";

/// The route of a lane read that the workgroup exchange does not take. `lanes` is the stage's subgroup size (0: not told). The sizes 64 and
/// 128 are held by the frame's window (`T::wave_read`) before this is asked; the arms for them stay so the function is total.
/// Wave32 and subgroup waves (`sg_waves`) are as they were. A wave64 program in a 64-lane subgroup of a graphics stage reads by shuffle
/// (the wave is the subgroup); compute has no proof here that the guest lane is the subgroup's lane (its identity is built on 32 lanes),
/// so a compute read the exchange cannot take is refused.
pub(super) fn lane_read(wave64: bool, sg_waves: bool, compute: bool, lanes: u32) -> LaneRead {
    if !wave64 {
        return LaneRead::Subgroup { mask: 31 };
    }
    if sg_waves {
        return LaneRead::Subgroup { mask: 63 };
    }
    match lanes {
        0 => LaneRead::Within32,
        64 if !compute => LaneRead::Subgroup { mask: 63 },
        l if l > 64 => LaneRead::Refused(OVER_64),
        _ => LaneRead::Refused(UNEXCHANGED),
    }
}

/// The warning of a wave64 first-lane read that stays in its subgroup (`wave_read_first`): the earlier text when the subgroup size was not
/// told, else the named refusal (a first-lane read needs the whole wave's mask, which no subgroup of another size than 64 holds, and the
/// 64-lane form is not made here either).
pub(super) fn first_lane_warning(lanes: u32, pc: u32) -> String {
    if lanes == 0 {
        format!("{pc:#x}: wave64 first-lane read within the 32-lane subgroup")
    } else {
        format!("{UNEXCHANGED}: {pc:#x}: a wave64 first-lane read outside the workgroup exchange on a {lanes}-lane subgroup")
    }
}

use crate::seal::{Evaluation, EvaluationPolicy, Off, On};

#[inline]
fn within_32_covered<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, frame: super::SgFrame,
) -> bool {
    if frame.refusal().is_some() {
        crate::decide!(P, evaluation, "wave.within_32.pass", true)
    } else {
        crate::decide!(P, evaluation, "wave.within_32.fail", false)
    }
}

#[inline]
fn unexchanged_covered<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, frame: super::SgFrame,
) -> bool {
    if frame.refusal().is_some() {
        crate::decide!(P, evaluation, "wave.unexchanged.pass", true)
    } else {
        crate::decide!(P, evaluation, "wave.unexchanged.fail", false)
    }
}

use super::what_if::wave_checks::{OUTSIDE_EXCHANGE, WITHIN_32};

/// The lane read `wave_read` makes when the workgroup exchange does not take it: a shuffle in the subgroup, with the route's warning.
pub(super) fn unexchanged_read<H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst, v: Word, lane: Word) -> R<Word> {
    let u = tr.t.u32;
    let route = lane_read(tr.spec.wave64, tr.sg_waves, tr.spec.stage == Stage::Compute, tr.subgroup_lanes);
    // A frame the size refuses was named by `frame_site` at this form (`wave_read`): not named a second time.
    let mask = match route {
        LaneRead::Subgroup { mask } => mask,
        LaneRead::Within32 => {
            let covered = tr.sealed_lowering(WITHIN_32.id, Some(ins.pc), tr.frame,
                within_32_covered::<Off>, within_32_covered::<On>);
            if !covered {
                tr.warn(format!("{:#x}: {WITHIN_32_WARNING}", ins.pc));
            }
            31
        }
        LaneRead::Refused(name) => {
            let covered = tr.sealed_lowering(OUTSIDE_EXCHANGE.id, Some(ins.pc), tr.frame,
                unexchanged_covered::<Off>, unexchanged_covered::<On>);
            if !covered {
                tr.warn(format!("{name}: {:#x}: {UNEXCHANGED_WARNING} on a {}-lane subgroup", ins.pc, tr.subgroup_lanes));
            }
            31
        }
    };
    // (Subgroup waves: lanes past the subgroup are absent, read 0.)
    let k = tr.u(mask);
    let l = e(tr.b.bitwise_and(u, None, lane, k))?;
    Ok(tr.lane_fetch(v, l)?.0)
}

#[cfg(test)]
mod tests {
    use super::super::tests::{cs_spec, ps_spec};
    use super::super::*;
    use super::{first_lane_warning, lane_read, lane_slots_of, read_slot, readlane_lane, writelane_lane, LaneRead, OVER_64, UNEXCHANGED};

    #[test]
    fn the_lane_is_the_select_modulo_the_wave_size() {
        for s1 in 0..=64u32 {
            assert_eq!(writelane_lane(s1, false), s1 % 32, "wave32 select {s1}");
            assert_eq!(writelane_lane(s1, true), s1 % 64, "wave64 select {s1}");
        }
        // The SGPR form: any 32-bit select, also taken modulo the wave size.
        for s1 in [65u32, 95, 96, 127, 128, 0xffff_ffff, 0x8000_0020] {
            assert_eq!(writelane_lane(s1, false), s1 % 32);
            assert_eq!(writelane_lane(s1, true), s1 % 64);
        }
    }

    fn op(name: &str) -> u32 {
        crate::tables::VOP3.iter().find(|(_, x)| x.split('/').next() == Some(name)).unwrap_or_else(|| panic!("{name}")).0 as u32
    }

    /// `v_writelane_b32 v1, s0, <s1>; s_endpgm` with `s1` the raw source-1 operand field (128 + n is the inline constant n).
    fn words(s1: u32, wave64: bool, stage: Stage) -> Vec<u32> {
        let w = [0xd500_0000 | op("v_writelane_b32_e64") << 16 | 1, s1 << 9, 0xbf81_0000];
        let code = crate::decode_program(&w).unwrap();
        assert_eq!(code[0].base_name(), Some("v_writelane_b32"));
        let plan = crate::analysis::analyze(&code, 2, 0);
        let mut spec = if stage == Stage::Compute { cs_spec([64, 1, 1]) } else { ps_spec(&[]) };
        spec.wave64 = wave64;
        translate(&code, &plan, &spec).unwrap().spirv
    }

    fn has_const(spirv: &[u32], value: u32) -> bool {
        // OpConstant (43) of a 32-bit type: type, result, value.
        let (mut i, mut n) = (5, 0);
        while i < spirv.len() {
            if spirv[i] & 0xFFFF == 43 && spirv[i + 3] == value {
                n += 1;
            }
            i += ((spirv[i] >> 16) as usize).max(1);
        }
        n > 0
    }

    #[test]
    fn a_constant_lane_writes_the_lane_modulo_the_wave_size() {
        for stage in [Stage::Compute, Stage::Fragment] {
            for n in 0..=64u32 {
                let w32 = words(128 + n, false, stage);
                // Wave32: lane operand n is lane n % 32: the same words as the operand n % 32.
                assert_eq!(w32, words(128 + n % 32, false, stage), "wave32 lane {n}");
                // Wave64: lane operand n is lane n % 64 (64 is lane 0).
                assert_eq!(words(128 + n, true, stage), words(128 + n % 64, true, stage), "wave64 lane {n}");
            }
            // The two sizes differ where the modulo differs: lane 40 is lane 8 in wave32 and lane 40 in wave64.
            assert_ne!(words(128 + 40, true, stage), words(128 + 8, true, stage));
            assert_ne!(words(128 + 40, false, stage), words(128 + 40, true, stage));
            // Must change nothing: a lane below 32 compares the invocation's lane with that very lane.
            for n in 0..32u32 {
                let w = words(128 + n, false, stage);
                assert!(has_const(&w, n), "wave32 lane {n} compares with {n}");
            }
        }
    }

    #[test]
    fn a_lane_in_an_sgpr_is_masked_with_the_wave_size() {
        for stage in [Stage::Compute, Stage::Fragment] {
            // Source 1 is s4. Wave32 masks with 31 and not 63; wave64 masks with 63 and not 31.
            let w32 = words(4, false, stage);
            let w64 = words(4, true, stage);
            assert!(has_const(&w32, 31) && !has_const(&w32, 63));
            assert!(has_const(&w64, 63) && !has_const(&w64, 31));
        }
    }

    /// `[v_writelane_b32 v1, s0, <wl>;] v_readlane_b32 s2, v1, <rl>; s_endpgm` with `wl` and `rl` raw source-1 operand fields.
    fn read_words(wl: Option<u32>, rl: u32, wave64: bool, stage: Stage) -> (Vec<u32>, Vec<String>) {
        let mut w = Vec::new();
        if let Some(wl) = wl {
            w.extend([0xd500_0000 | op("v_writelane_b32_e64") << 16 | 1, wl << 9]);
        }
        w.extend([0xd500_0000 | op("v_readlane_b32_e64") << 16 | 2, 257 | rl << 9, 0xbf81_0000]);
        let code = crate::decode_program(&w).unwrap();
        assert!(code.iter().any(|i| i.base_name() == Some("v_readlane_b32")));
        let plan = crate::analysis::analyze(&code, 2, 0);
        let mut spec = if stage == Stage::Compute { cs_spec([64, 1, 1]) } else { ps_spec(&[]) };
        spec.wave64 = wave64;
        let out = translate(&code, &plan, &spec).unwrap();
        (out.spirv, out.warnings)
    }

    /// Opcodes in the module, to tell a spill-slot load (no subgroup shuffle) from a lane read (OpGroupNonUniformShuffle, 345).
    fn count_op(spirv: &[u32], opcode: u32) -> usize {
        let (mut i, mut n) = (5, 0);
        while i < spirv.len() {
            if spirv[i] & 0xFFFF == opcode {
                n += 1;
            }
            i += ((spirv[i] >> 16) as usize).max(1);
        }
        n
    }
    const SHUFFLE: u32 = 345;

    #[test]
    fn the_readlane_lane_is_the_select_modulo_the_wave_size() {
        for s1 in 0..=64u32 {
            assert_eq!(readlane_lane(s1, false), s1 % 32, "wave32 select {s1}");
            assert_eq!(readlane_lane(s1, true), s1 % 64, "wave64 select {s1}");
        }
        for s1 in [65u32, 95, 96, 127, 128, 0xffff_ffff, 0x8000_0020] {
            assert_eq!(readlane_lane(s1, false), s1 % 32);
            assert_eq!(readlane_lane(s1, true), s1 % 64);
        }
    }

    #[test]
    fn a_constant_readlane_reads_the_lane_modulo_the_wave_size() {
        for stage in [Stage::Compute, Stage::Fragment] {
            for n in 0..=64u32 {
                // Wave32: operand n is lane n % 32, the same words as that operand.
                assert_eq!(read_words(None, 128 + n, false, stage).0, read_words(None, 128 + n % 32, false, stage).0, "wave32 lane {n}");
                // Wave64: operand n is lane n % 64 (64 is lane 0).
                assert_eq!(read_words(None, 128 + n, true, stage).0, read_words(None, 128 + n % 64, true, stage).0, "wave64 lane {n}");
            }
            // The sizes differ where the modulo differs: lane 40 is lane 8 in wave32.
            assert_eq!(read_words(None, 128 + 40, false, stage).0, read_words(None, 128 + 8, false, stage).0);
            assert_ne!(read_words(None, 128 + 40, true, stage).0, read_words(None, 128 + 8, true, stage).0);
            assert!(has_const(&read_words(None, 128 + 40, true, stage).0, 40));
            // Must change nothing: a lane below 32 is read as the operand says, and reads by a subgroup shuffle.
            for n in 0..32u32 {
                let w = read_words(None, 128 + n, false, stage).0;
                assert!(has_const(&w, n), "wave32 lane {n}");
                assert_eq!(count_op(&w, SHUFFLE), 1, "wave32 lane {n}");
            }
        }
    }

    #[test]
    fn a_readlane_lane_in_an_sgpr_is_masked_with_the_wave_size() {
        for stage in [Stage::Compute, Stage::Fragment] {
            // Source 1 is s4 (and the negative inline constants 193 to 208: S1 is the 32-bit value -1 to -16). Wave32 masks with 31.
            for s1 in std::iter::once(4u32).chain(193..=208) {
                let w32 = read_words(None, s1, false, stage).0;
                assert!(has_const(&w32, 31) && !has_const(&w32, 63), "wave32 operand {s1}");
            }
        }
    }

    #[test]
    fn a_writelane_then_a_readlane_of_the_same_hardware_lane_round_trips() {
        for stage in [Stage::Compute, Stage::Fragment] {
            // Wave32: write lane 1, read lane 33 (and the other way round, and 0/32, 31/63, 64/32): the slot is read, no shuffle,
            // and the module is the one of the same lane operand written and read.
            for (a, b) in [(1u32, 33u32), (33, 1), (0, 32), (32, 0), (0, 64), (64, 0), (31, 63), (63, 31), (5, 37)] {
                let cross = read_words(Some(128 + a), 128 + b, false, stage).0;
                assert_eq!(count_op(&cross, SHUFFLE), 0, "wave32 write {a} read {b} reads the slot");
                let same = read_words(Some(128 + a), 128 + a, false, stage).0;
                assert_eq!(cross, same, "wave32 write {a} read {b}");
            }
            // Must change nothing: the same operand written and read is the slot, and a lane written elsewhere is the shuffle.
            assert_eq!(count_op(&read_words(Some(128 + 3), 128 + 3, false, stage).0, SHUFFLE), 0);
            assert_eq!(count_op(&read_words(Some(128 + 3), 128 + 4, false, stage).0, SHUFFLE), 1);
            // Wave64: lanes 1 and 33 are different lanes (the write of lane 1 does not feed a read of lane 33); 0 and 64 are the same.
            // (A wave64 compute read may exchange through workgroup memory, so the lane read is told by the module, not by a shuffle.)
            assert_ne!(read_words(Some(128 + 1), 128 + 33, true, stage).0, read_words(Some(128 + 1), 128 + 1, true, stage).0);
            assert_eq!(count_op(&read_words(Some(128 + 1), 128 + 1, true, stage).0, SHUFFLE), 0);
            assert_eq!(read_words(Some(128), 128 + 64, true, stage).0, read_words(Some(128), 128, true, stage).0);
            assert_eq!(read_words(Some(128 + 64), 128, true, stage).0, read_words(Some(128), 128, true, stage).0);
        }
    }

    #[test]
    fn the_slots_of_one_hardware_lane_are_found_in_a_fixed_order() {
        let mut m: crate::HashMap<(u32, u32), u32> = crate::HashMap::default();
        for (i, l) in [33u32, 1, 65, 2].into_iter().enumerate() {
            m.insert((7, l), 100 + i as u32);
        }
        m.insert((8, 1), 200);
        assert_eq!(lane_slots_of(&m, 7, 1, false), vec![(1, 101), (33, 100), (65, 102)]);
        assert_eq!(lane_slots_of(&m, 7, 97, false), vec![(1, 101), (33, 100), (65, 102)]);
        assert_eq!(lane_slots_of(&m, 7, 1, true), vec![(1, 101), (65, 102)]);
        assert_eq!(lane_slots_of(&m, 7, 33, true), vec![(33, 100)]);
        assert_eq!(read_slot(&m, 7, 33, false), Some(100));
        assert_eq!(read_slot(&m, 7, 97, false), Some(101));
        assert_eq!(read_slot(&m, 7, 3, false), None);
        assert_eq!(read_slot(&m, 9, 1, false), None);
    }

    /// `v_readlane_b32 s2, v1, <rl>; s_endpgm` translated for a stage in subgroups of `lanes` invocations (None: `translate`, not told).
    fn rl_module(rl: u32, wave64: bool, stage: Stage, lanes: Option<u32>) -> (Vec<u32>, Vec<String>) {
        let w = [0xd500_0000 | op("v_readlane_b32_e64") << 16 | 2, 257 | rl << 9, 0xbf81_0000];
        let code = crate::decode_program(&w).unwrap();
        let plan = crate::analysis::analyze(&code, 2, 0);
        let mut spec = if stage == Stage::Compute { cs_spec([64, 1, 1]) } else { ps_spec(&[]) };
        spec.wave64 = wave64;
        let out = match lanes {
            Some(n) => translate_for_subgroup(&code, &plan, &spec, n),
            None => translate(&code, &plan, &spec),
        }
        .unwrap();
        (out.spirv, out.warnings)
    }
    fn named(w: &[String], name: &str) -> bool {
        w.first().is_some_and(|m| m.starts_with(&format!("{name}:")))
    }
    const BARRIER: u32 = 224;

    #[test]
    fn the_route_of_a_lane_read_the_exchange_does_not_take_is_set_by_the_subgroup_size() {
        for compute in [false, true] {
            // Must change nothing: a wave32 program and subgroup waves read as before, whatever the subgroup size.
            for lanes in (0..=130u32).chain([256, 0xffff_ffff]) {
                assert_eq!(lane_read(false, false, compute, lanes), LaneRead::Subgroup { mask: 31 });
                assert_eq!(lane_read(false, true, compute, lanes), LaneRead::Subgroup { mask: 31 });
                assert_eq!(lane_read(true, true, compute, lanes), LaneRead::Subgroup { mask: 63 });
            }
            // Wave64: not told is the earlier warning; 1 to 63 lanes (a subgroup that cannot hold lanes 32 to 63) is refused by name.
            assert_eq!(lane_read(true, false, compute, 0), LaneRead::Within32);
            for lanes in 1..64u32 {
                assert_eq!(lane_read(true, false, compute, lanes), LaneRead::Refused(UNEXCHANGED), "{lanes} lanes");
            }
            // More than 64 lanes: several windows, refused by name (any value, a power of two or not).
            for lanes in [65u32, 96, 127, 128, 129, 256, 0xffff_ffff] {
                assert_eq!(lane_read(true, false, compute, lanes), LaneRead::Refused(OVER_64), "{lanes} lanes");
            }
        }
        // A 64-lane subgroup holds the wave: a graphics stage shuffles within it; compute (no proof of its lane numbering) is refused.
        assert_eq!(lane_read(true, false, false, 64), LaneRead::Subgroup { mask: 63 });
        assert_eq!(lane_read(true, false, true, 64), LaneRead::Refused(UNEXCHANGED));
        assert!(first_lane_warning(0, 0x10).contains("wave64 first-lane read within the 32-lane subgroup"));
        assert!(first_lane_warning(32, 0x10).starts_with("wave64_lane_read_unexchanged:"));
    }

    #[test]
    fn a_wave64_pixel_lane_read_on_a_made_up_32_lane_report_is_refused_by_name_and_on_a_64_lane_report_shuffles() {
        // Lane 33 (a constant) and the lane in an SGPR (s4), both in a wave64 pixel stage.
        for rl in [128 + 33, 128 + 63, 4] {
            let (spirv, warn) = rl_module(rl, true, Stage::Fragment, Some(32));
            assert!(named(&warn, "wave64_lane_read_unexchanged"), "operand {rl}: {warn:?}");
            assert!(!warn.iter().any(|m| m.contains("within the 32-lane subgroup")));
            assert_eq!(count_op(&spirv, SHUFFLE), 1);
            // A size no guest wave fits in is refused by the frame, once, by its name (`sgframe`); the lane read keeps its one shuffle.
            for (lanes, name) in [(1u32, "subgroup_below_guest_wave"), (16, "subgroup_below_guest_wave"), (31, "subgroup_size_not_power_of_two"), (48, "subgroup_size_not_power_of_two"), (63, "subgroup_size_not_power_of_two")] {
                let (spirv, warn) = rl_module(rl, true, Stage::Fragment, Some(lanes));
                assert!(named(&warn, name), "{lanes} lanes: {warn:?}");
                assert_eq!(warn.len(), 1, "{lanes} lanes: named once: {warn:?}");
                assert_eq!(count_op(&spirv, SHUFFLE), 1);
            }
            // A 64-lane report: the wave is the subgroup, one shuffle of the lane masked with 63 (not 31), no warning, no barrier.
            let (spirv, warn) = rl_module(rl, true, Stage::Fragment, Some(64));
            assert!(warn.is_empty(), "operand {rl}: {warn:?}");
            assert_eq!(count_op(&spirv, SHUFFLE), 1);
            assert_eq!(count_op(&spirv, BARRIER), 0);
            assert!(has_const(&spirv, 63) && !has_const(&spirv, 31), "operand {rl}");
            // A 128-lane report holds the wave as a window of 64 lanes (`sgframe`): one shuffle too, the lane taken in the window of the
            // invocation (the window base mask !63 is in the module), no refusal.
            let (spirv, warn) = rl_module(rl, true, Stage::Fragment, Some(128));
            assert!(warn.is_empty(), "operand {rl}: {warn:?}");
            assert_eq!(count_op(&spirv, SHUFFLE), 1);
            assert_eq!(count_op(&spirv, BARRIER), 0);
            assert!(has_const(&spirv, !63u32), "operand {rl}");
            // More lanes than a ballot holds are refused by the frame's name.
            assert!(named(&rl_module(rl, true, Stage::Fragment, Some(256)).1, "subgroup_over_ballot_width"));
            // Not told: the translation and the warning every caller had before.
            let (before, warn) = rl_module(rl, true, Stage::Fragment, None);
            assert!(warn.iter().any(|m| m.contains("wave64 lane read within the 32-lane subgroup")), "{warn:?}");
            assert_eq!(rl_module(rl, true, Stage::Fragment, Some(0)).0, before);
        }
        // Lane 33 of a 64-lane report is read as lane 33 (the constant is in the module), not as lane 1.
        assert!(has_const(&rl_module(128 + 33, true, Stage::Fragment, Some(64)).0, 33));
    }

    #[test]
    fn a_wave64_compute_lane_read_in_a_uniform_block_takes_the_exchange_where_the_subgroup_is_32_or_not_told() {
        let (before, warn) = rl_module(128 + 33, true, Stage::Compute, None);
        assert!(warn.is_empty(), "{warn:?}");
        assert!(count_op(&before, BARRIER) > 0 && count_op(&before, SHUFFLE) == 0, "the exchange: workgroup barriers, no lane shuffle");
        assert!(has_const(&before, 33));
        // A lane-33 read on a made-up 32-lane report goes through the exchange (a 32-lane subgroup does not hold lane 33): the module is
        // the one of a translation not told the size, the report changes nothing.
        for lanes in [0u32, 32] {
            for rl in [128 + 33, 4] {
                assert_eq!(rl_module(rl, true, Stage::Compute, Some(lanes)), rl_module(rl, true, Stage::Compute, None), "{lanes} lanes, operand {rl}");
            }
        }
        // A size that is a frame refusal is named by it, once; the exchange is still the read.
        for (lanes, name) in [(1u32, "subgroup_below_guest_wave"), (16, "subgroup_below_guest_wave"), (48, "subgroup_size_not_power_of_two"), (256, "subgroup_over_ballot_width")] {
            let (spirv, warn) = rl_module(128 + 33, true, Stage::Compute, Some(lanes));
            assert!(named(&warn, name) && warn.len() == 1, "{lanes} lanes: {warn:?}");
            assert!(count_op(&spirv, BARRIER) > 0, "{lanes} lanes");
        }
        // 64 and 128 lanes hold the wave as a window (`sgframe`): one shuffle in the window, no barrier, no warning.
        for lanes in [64u32, 128] {
            for rl in [128 + 33, 4] {
                let (spirv, warn) = rl_module(rl, true, Stage::Compute, Some(lanes));
                assert!(warn.is_empty(), "{lanes} lanes, operand {rl}: {warn:?}");
                assert_eq!((count_op(&spirv, SHUFFLE), count_op(&spirv, BARRIER)), (1, 0), "{lanes} lanes, operand {rl}");
            }
        }
    }

    #[test]
    fn a_wave32_lane_read_does_not_change_where_the_subgroup_is_32_or_not_told() {
        for stage in [Stage::Fragment, Stage::Compute] {
            for rl in [128 + 3, 128 + 33, 4] {
                let before = rl_module(rl, false, stage, None);
                assert!(before.1.is_empty(), "{:?}", before.1);
                // Must change nothing: 0 (not told) and 32 lanes are today's module word for word.
                for lanes in [0u32, 32] {
                    assert_eq!(rl_module(rl, false, stage, Some(lanes)), before, "stage {stage:?}, {lanes} lanes, operand {rl}");
                }
                // A wide subgroup reads inside the window of the invocation (one shuffle, base mask in the module); a size no wave fits in
                // is named once and keeps the shuffle.
                for lanes in [64u32, 128] {
                    let (spirv, warn) = rl_module(rl, false, stage, Some(lanes));
                    assert!(warn.is_empty() && count_op(&spirv, SHUFFLE) == 1 && has_const(&spirv, !31u32), "{stage:?} {lanes} lanes: {warn:?}");
                }
                for (lanes, name) in [(16u32, "subgroup_below_guest_wave"), (256, "subgroup_over_ballot_width")] {
                    assert!(named(&rl_module(rl, false, stage, Some(lanes)).1, name), "{stage:?} {lanes} lanes");
                }
            }
        }
    }

    #[test]
    fn a_wave64_first_lane_read_outside_the_exchange_is_named_when_the_subgroup_size_is_told() {
        // v_readfirstlane_b32 s8, v0; s_endpgm.
        let code = crate::decode_program(&[0x7e00_0000 | 8 << 17 | 2 << 9 | 256, 0xbf81_0000]).unwrap();
        assert_eq!(code[0].base_name(), Some("v_readfirstlane_b32"));
        let plan = crate::analysis::analyze(&code, 2, 0);
        let warnings = |wave64: bool, lanes: u32| {
            let mut spec = ps_spec(&[]);
            spec.wave64 = wave64;
            translate_for_subgroup(&code, &plan, &spec, lanes).unwrap().warnings
        };
        assert!(warnings(true, 0).first().is_some_and(|m| m.contains("wave64 first-lane read within the 32-lane subgroup")), "{:?}", warnings(true, 0));
        // A 32-lane report cannot hold the wave: refused by name.
        assert!(named(&warnings(true, 32), "wave64_lane_read_unexchanged"), "{:?}", warnings(true, 32));
        // A size no wave fits in is named once, by its frame.
        for (lanes, name) in [(16u32, "subgroup_below_guest_wave"), (48, "subgroup_size_not_power_of_two"), (256, "subgroup_over_ballot_width")] {
            let w = warnings(true, lanes);
            assert!(named(&w, name) && w.len() == 1, "{lanes} lanes: {w:?}");
        }
        // 64 and 128 lanes hold the wave as a window: the first active lane of the window's ballot words, no warning.
        for lanes in [64u32, 128] {
            assert!(warnings(true, lanes).is_empty(), "{lanes} lanes: {:?}", warnings(true, lanes));
        }
        // Wave32: no warning on any size a wave fits in.
        for lanes in [0u32, 32, 64, 128] {
            assert!(warnings(false, lanes).is_empty(), "{lanes} lanes");
        }
    }
}
