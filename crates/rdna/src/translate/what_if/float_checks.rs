use super::{Masked, Projection, Site, Verdict, Visit};
use crate::{
    Enc, Inst,
    translate::floatmode::{self, FloatMode, HwReg, refusal},
};

const HWREG: &str =
    "AMD RDNA2 ISA §12.2 SOPK: SIMM16 offset[10:6], size[15:11]+1, hwRegId[5:0]; Table 16 MODE";
const SOP: &str = "AMD RDNA2 ISA §12.5 S_ROUND_MODE and S_DENORM_MODE, SIMM16[3:0], Table 4 MODE";
const LAUNCH: &str =
    "AMD RDNA2 ISA Table 4 MODE; Mesa gfx103 *_PGM_RSRC1 FLOAT_MODE, IEEE_MODE, FP16_OVFL";
const FLUSH: &str = "AMD RDNA1 ISA Table 80 V_MAD_F32 and RDNA1 ISA V_RCP_F32/V_RSQ_F32; RDNA2 ISA Table 4 FP_DENORM";
const LAUNCH_FIELDS: &str =
    "MODE[9:0] and MODE[23] from FLOAT_MODE, DX10_CLAMP, IEEE_MODE, FP16_OVFL in PGM_RSRC1";
const LAUNCH_CLASSES: &str =
    "PGM_RSRC1 classes, index=any_directed_rounding+2*any_partial_denorm+4*IEEE_MODE+8*FP16_OVFL";

const fn site(id: &'static str, refusal: &'static str, source: &'static str) -> Site {
    Site {
        id,
        refusal,
        source,
        stand_in: "V",
    }
}

const GETREG_RANGE: &Site = &site("site.eecd2fc6cd24.1", refusal::HWREG_PAST_BIT_31, HWREG);
const SET_IMM_RANGE: &Site = &site("site.59e493d3c599.1", refusal::HWREG_PAST_BIT_31, HWREG);
const SET_REG_RANGE: &Site = &site("site.7c46683b6c23.1", refusal::HWREG_PAST_BIT_31, HWREG);
const SOP_CHANGE: &Site = &site("site.be0134524897.1", refusal::MODE_CHANGED, SOP);
const SET_CHANGE: &Site = &site("site.b13581babd3f.1", "float_mode_setreg_refused", HWREG);
const GET_ERROR_BRANCH: &Site = &site("site.9619b36131ae.1", refusal::HWREG_PAST_BIT_31, HWREG);
const GET_WARNING: &Site = &site("site.c8087e113c04.1", refusal::HWREG_PAST_BIT_31, HWREG);
const GET_OTHER: &Site = &site(
    "site.8b6b9642277d.1",
    "float_getreg_register_unsupported",
    HWREG,
);
const UNSUPPORTED_MODE: &Site = &site(
    "site.536a3704d5af.1",
    "launch_float_mode_unsupported",
    LAUNCH,
);
const FLUSH_WARNING: &Site = &site("site.0edb7a09bfe8.1", refusal::FLUSH_OP_IN_PRESERVE, FLUSH);

fn from_mode_bits(word: u32) -> FloatMode {
    FloatMode::from_word(word).unwrap()
}

fn launch_domain() -> Projection {
    let mut result = Projection {
        fields: LAUNCH_CLASSES,
        encodings: 16,
        applicable_bits: 0,
        pass_bits: 0,
    };
    for index in 0..16 {
        // Each set bit represents an entire category identified by FloatMode::refusal.
        let word =
            u32::from(index & 1) | (u32::from(index & 2) << 3) | (u32::from(index & 12) << 7);
        result.observe(index, Some(from_mode_bits(word).refusal().is_none()));
    }
    result
}

fn sop_domain(name: &str, simm16: u16) -> Projection {
    let (fields, shift) = if name == "s_round_mode" {
        ("launch MODE.FP_ROUND", 0)
    } else {
        ("launch MODE.FP_DENORM", 4)
    };
    let mut result = Projection {
        fields,
        encodings: 16,
        applicable_bits: 0,
        pass_bits: 0,
    };
    for index in 0..16 {
        result.observe(
            index,
            floatmode::sop_mode_matches(from_mode_bits(u32::from(index) << shift), name, simm16),
        );
    }
    result
}

fn flush_domain(code: &[Inst]) -> Projection {
    let mut result = Projection {
        fields: "launch MODE.FP_DENORM[1:0] (single precision)",
        encodings: 4,
        applicable_bits: 0,
        pass_bits: 0,
    };
    for bits in 0..4 {
        let mode = from_mode_bits(u32::from(bits) << 4);
        result.observe(
            bits,
            Some(floatmode::flush_in_preserve(mode, code).is_none()),
        );
    }
    result
}

fn setreg(ins: &Inst, name: &str, launch: Option<FloatMode>, mut visit: impl FnMut(Visit)) {
    let simm16 = ins.simm16();
    let operand = u32::from(simm16);
    let hwreg = HwReg::decode(simm16);
    let imm = name == "s_setreg_imm32_b32" && ins.lit.is_some();
    let range_site = if imm { SET_IMM_RANGE } else { SET_REG_RANGE };
    if !floatmode::is_mode_register(simm16) {
        visit(Visit::exact(range_site, operand, None, "not_a_MODE_access"));
        visit(Visit::exact(SET_CHANGE, operand, None, "not_a_MODE_access"));
        return;
    }
    let mask = hwreg.mask();
    visit(Visit::exact(range_site, operand, Some(mask.is_some()), "-"));
    let verdict = match (launch, mask, ins.lit.filter(|_| imm)) {
        (Some(mode), _, _) => Verdict::Exact(matches!(
            floatmode::setreg_verdict(mode, name, simm16, ins.lit),
            Ok(None)
        )),
        (None, Some(mask), Some(value)) => Verdict::Masked(Masked {
            fields: LAUNCH_FIELDS,
            variable: from_mode_bits(0x7ff).mode_register(),
            mask,
            expected: (value << hwreg.offset) & mask,
        }),
        // The register form has no translation-time value; the strict predicate
        // always warns. Out-of-range slices also always produce a warning.
        (None, _, _) => Verdict::Exact(false),
    };
    visit(Visit {
        site: SET_CHANGE,
        operand: Some(u64::from(operand)),
        verdict,
    });
}

/// Float mode has a domain even when RSRC1 is unreadable. The program must
/// already have reliable instruction boundaries. The matched POPS wait only
/// removes its scalar setup and poll, which admit no MODE writes or VALU ops.
pub fn float_mode(code: &[Inst], launch: Option<FloatMode>, mut visit: impl FnMut(Visit)) {
    let verdict = launch.map_or_else(
        || Verdict::Projected(launch_domain()),
        |mode| Verdict::Exact(mode.refusal().is_none()),
    );
    visit(Visit {
        site: UNSUPPORTED_MODE,
        operand: launch.map(|mode| u64::from(mode.word())),
        verdict,
    });

    let (verdict, operand) = if let Some(mode) = launch {
        let failed = floatmode::flush_in_preserve(mode, code);
        (
            Verdict::Exact(failed.is_none()),
            failed.map(|ins| u64::from(ins.pc)),
        )
    } else {
        (Verdict::Projected(flush_domain(code)), None)
    };
    visit(Visit {
        site: FLUSH_WARNING,
        operand,
        verdict,
    });

    for ins in code {
        let Some(name) = ins.base_name() else {
            continue;
        };
        let simm16 = ins.simm16();
        match (ins.enc, name) {
            (Enc::Sopp, "s_round_mode" | "s_denorm_mode") => {
                let verdict = launch.map_or_else(
                    || Verdict::Projected(sop_domain(name, simm16)),
                    |mode| {
                        Verdict::Exact(
                            floatmode::sop_mode_matches(mode, name, simm16) == Some(true),
                        )
                    },
                );
                visit(Visit {
                    site: SOP_CHANGE,
                    operand: Some(u64::from(ins.pc)),
                    verdict,
                });
            }
            (Enc::Sopk, "s_setreg_b32" | "s_setreg_imm32_b32") => {
                setreg(ins, name, launch, &mut visit);
            }
            (Enc::Sopk, "s_getreg_b32") => {
                let mode_reg = floatmode::is_mode_register(simm16);
                visit(Visit::exact(GET_OTHER, ins.pc, Some(mode_reg), "-"));
                let pass = mode_reg.then(|| HwReg::decode(simm16).mask().is_some());
                for site in [GETREG_RANGE, GET_ERROR_BRANCH, GET_WARNING] {
                    visit(Visit::exact(site, ins.pc, pass, "not_a_MODE_access"));
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::translate::{tests::cs_spec, translate};

    fn inst_words(opcode: u32, simm16: u16, extra: Option<u32>) -> Vec<u32> {
        let mut words = vec![opcode | u32::from(simm16)];
        words.extend(extra);
        words.push(0xbf81_0000);
        words
    }

    fn row(code: &[Inst], mode: Option<FloatMode>, site: &'static Site) -> Verdict {
        let mut result = None;
        float_mode(code, mode, |row| {
            if row.site == site {
                assert!(result.replace(row.verdict).is_none(), "{site:?}");
            }
        });
        result.unwrap_or_else(|| panic!("no {site:?} visit"))
    }

    #[test]
    fn all_launch_mode_encodings_match_the_guard_partition() {
        let program = crate::decode_native_program(&[0xbf81_0000]).unwrap();
        let Verdict::Projected(domain) = row(&program, None, UNSUPPORTED_MODE) else {
            unreachable!()
        };
        for word in 0..2048u32 {
            let mode = from_mode_bits(word);
            let directed = matches!(word & 3, 1 | 2) || matches!((word >> 2) & 3, 1 | 2);
            let partial = matches!((word >> 4) & 3, 1 | 2) || matches!((word >> 6) & 3, 1 | 2);
            let index = u32::from(directed) | u32::from(partial) << 1 | (word >> 7) & 12;
            assert_eq!(
                row(&program, Some(mode), UNSUPPORTED_MODE),
                Verdict::Exact(domain.pass_bits >> index & 1 != 0)
            );
        }
        // FP_ROUND 1 (word 1) is the refusal of the launch mode; IEEE_MODE and FP16_OVFL (words 1 << 9, 1 << 10) have translation rules and pass.
        let mut spec = cs_spec([1, 1, 1]);
        spec.float_mode = Some(from_mode_bits(1));
        let fail = translate(&program, &crate::analysis::Plan::default(), &spec).unwrap();
        assert!(
            fail.warnings
                .iter()
                .any(|w| w.contains(refusal::ROUND_DIRECTED))
        );
        for word in [1 << 9, 1 << 10, 3 << 9] {
            spec.float_mode = Some(from_mode_bits(word));
            let taken = translate(&program, &crate::analysis::Plan::default(), &spec).unwrap();
            assert!(taken.warnings.is_empty(), "{word:#x}: {:?}", taken.warnings);
        }
        spec.float_mode = Some(from_mode_bits(1 << 8));
        let pass = translate(&program, &crate::analysis::Plan::default(), &spec).unwrap();
        assert!(pass.warnings.is_empty(), "{:?}", pass.warnings);
    }

    #[test]
    fn sop_mode_and_hwreg_terms_match_real_translation() {
        let mode = from_mode_bits(0x0c0);
        let mut spec = cs_spec([1, 1, 1]);
        spec.float_mode = Some(mode);
        let native_warnings = |program: &[Inst]| {
            translate(program, &crate::analysis::Plan::default(), &spec)
                .unwrap()
                .warnings
        };
        // The literal 0x1c has the matching low nibble but still refuses.
        for (op, matching) in [(36, 0), (37, 12)] {
            for simm in [0, 1, 12, 15, 0x1c, 0xffff] {
                let program =
                    crate::decode_native_program(&inst_words(0xbf80_0000 | op << 16, simm, None))
                        .unwrap();
                let Verdict::Projected(domain) = row(&program, None, SOP_CHANGE) else {
                    unreachable!()
                };
                let passes = simm == matching;
                assert_eq!(
                    row(&program, Some(mode), SOP_CHANGE),
                    Verdict::Exact(passes)
                );
                assert_eq!(domain.pass_bits >> matching & 1 != 0, passes);
                assert_eq!(
                    native_warnings(&program)
                        .iter()
                        .any(|w| w.contains(refusal::MODE_CHANGED)),
                    !passes
                );
            }
        }

        for offset in 0..32u16 {
            for size in 1..=32u16 {
                let simm = 1 | offset << 6 | (size - 1) << 11;
                for (op, extra, sites) in [
                    (18, None, &[GETREG_RANGE, GET_ERROR_BRANCH, GET_WARNING][..]),
                    (19, None, &[SET_REG_RANGE][..]),
                    (21, Some(0), &[SET_IMM_RANGE][..]),
                ] {
                    let words = inst_words(0xb000_0000 | op << 23 | 4 << 16, simm, extra);
                    let program = crate::decode_native_program(&words).unwrap();
                    for &site in sites {
                        assert_eq!(
                            row(&program, None, site),
                            Verdict::Exact(offset + size <= 32)
                        );
                        assert_eq!(
                            row(&program, Some(mode), site),
                            Verdict::Exact(offset + size <= 32)
                        );
                    }
                }
            }
        }
        // Neighboring offsets can differ inside the 10-bit joint domain.
        for (offset, size) in [(15, 16), (16, 16), (17, 16)] {
            let simm = 1 | offset << 6 | (size - 1) << 11;
            let program = crate::decode_native_program(&inst_words(
                0xb000_0000 | 18 << 23 | 4 << 16,
                simm,
                None,
            ))
            .unwrap();
            assert_eq!(
                native_warnings(&program)
                    .iter()
                    .any(|w| w.contains(refusal::HWREG_PAST_BIT_31)),
                offset == 17
            );
        }
        for id in 0..64 {
            let program = crate::decode_native_program(&inst_words(
                0xb000_0000 | 18 << 23 | 4 << 16,
                id,
                None,
            ))
            .unwrap();
            assert_eq!(
                row(&program, Some(mode), GET_OTHER),
                Verdict::Exact(id == 1)
            );
            assert_eq!(
                native_warnings(&program)
                    .iter()
                    .any(|w| w.contains("returns 0")),
                id != 1
            );
        }

        let simm = 1 | 4 << 6 | 3 << 11;
        for value in [0, 12, 14, 0xffff_fffc, 0xaaaaaaaa, 0x55555555, u32::MAX] {
            let program = crate::decode_native_program(&inst_words(
                0xb000_0000 | 21 << 23 | 4 << 16,
                simm,
                Some(value),
            ))
            .unwrap();
            let Verdict::Masked(domain) = row(&program, None, SET_CHANGE) else {
                unreachable!()
            };
            for modeword in 0..2048 {
                let mode = from_mode_bits(modeword);
                let pass = mode.mode_register() & domain.mask == domain.expected;
                assert_eq!(row(&program, Some(mode), SET_CHANGE), Verdict::Exact(pass));
            }
            assert_eq!(
                native_warnings(&program)
                    .iter()
                    .any(|w| w.contains(refusal::MODE_CHANGED)),
                value & 15 != 12
            );
        }
    }

    #[test]
    fn preserve_mode_reports_the_first_incompatible_float_instruction() {
        let op = crate::tables::VOP1
            .iter()
            .find(|(_, names)| names.split('/').next() == Some("v_rcp_f32"))
            .unwrap()
            .0;
        let words = [
            0xbf80_0000,
            0x7e00_0000 | u32::from(op) << 9 | 256,
            0xbf81_0000,
        ];
        let program = crate::decode_native_program(&words).unwrap();
        let plan = crate::analysis::Plan::default();
        let Verdict::Projected(domain) = row(&program, None, FLUSH_WARNING) else {
            unreachable!()
        };
        assert_eq!(domain.pass_bits, 0b0111);
        for denorm in 0..4 {
            let mode = from_mode_bits(denorm << 4);
            let mut spec = cs_spec([1, 1, 1]);
            spec.float_mode = Some(mode);
            let native = translate(&program, &plan, &spec).unwrap();
            assert_eq!(
                native
                    .warnings
                    .iter()
                    .any(|w| w.contains(refusal::FLUSH_OP_IN_PRESERVE)),
                denorm == 3
            );
            assert_eq!(
                row(&program, Some(mode), FLUSH_WARNING),
                Verdict::Exact(denorm != 3)
            );
        }
    }
}
