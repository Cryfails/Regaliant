//! The lane `v_writelane_b32` writes.
//!
//! RDNA2 ISA, 12.12 VOP3A & VOP3B Instructions, opcode 865 (`V_WRITELANE_B32`): "Lane is S1 % (32 if wave32, 64 if wave64)."
//! The lane select is taken modulo the program's wave size, so a wave32 program's lane operand 32 to 63 writes lane 0 to 31
//! and a wave64 program's lane operand is taken modulo 64. The wave size is the program's own (`Spec::wave64`), not a fixed 64.
//!
//! Cost: none per frame beyond what the instruction already costs. A constant lane (an inline constant 0 to 64) is reduced at
//! translation time; a lane in an SGPR adds the one AND the translator already emitted, with a mask of 31 or 63 instead of 63.

/// The hardware lane `v_writelane_b32` writes for a lane select `s1` in a wave of 32 (`wave64` false) or 64 lanes.
pub(super) fn writelane_lane(s1: u32, wave64: bool) -> u32 {
    s1 & writelane_mask(wave64)
}

/// The mask that takes a lane select modulo the wave size (32 or 64, a power of two).
pub(super) fn writelane_mask(wave64: bool) -> u32 {
    if wave64 {
        63
    } else {
        31
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{cs_spec, ps_spec};
    use super::super::*;
    use super::writelane_lane;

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
}
