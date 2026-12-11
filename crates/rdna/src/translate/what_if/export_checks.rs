use super::{Projection, Site, Verdict, Visit};
use crate::{
    Enc, Inst,
    translate::{
        Stage,
        mem::{self, ExportTarget},
    },
};

const TARGET: &Site = &Site {
    id: "site.5a18f22601aa.1",
    refusal: "export_target_undefined",
    source: "AMD RDNA2 ISA Table 106, EXP TARGET. Translator separately names unsupported additional positions.",
    stand_in: "V",
};
const PACKED_DEPTH: &Site = &Site {
    id: "site.afd44c70a1c9.1",
    refusal: "mrtz_compressed_export_enable",
    source: "AMD RDNA2 ISA Table 106, EXP COMPR and EN",
    stand_in: "V",
};
const COLOR_FORMAT: &Site = &Site {
    id: "site.227346531d38.1",
    refusal: "export_format_undefined",
    source: "Mesa gfx103 SPI_SHADER_COL_FORMAT and SPI_SHADER_EX_FORMAT; AMD RDNA2 ISA Table 106",
    stand_in: "V",
};

/// Early export guards use the decoded EXP fields and the selected color
/// format nibble. This observes the focused field when the register is
/// unknown, without choosing a replacement value for the real command.
pub fn memory_exports(
    code: &[Inst],
    stage: Stage,
    color_format: Option<u32>,
    mut visit: impl FnMut(Visit),
) {
    for ins in code.iter().filter(|ins| ins.enc == Enc::Exp) {
        let target = mem::export_target(ins.exp_target());
        visit(Visit::exact(
            TARGET,
            ins.pc,
            Some(target != ExportTarget::Undefined),
            "-",
        ));
        // A no-write export (`export_enable_empty_color_no_write`) returns in `mem::export` before the colour format is read, so the audit
        // asks no format of it (the MRTZ enable rule above passes EN=0 for COMPR 1, as the translation does).
        let no_write = mem::export_writes_nothing(ins);
        match target {
            ExportTarget::Depth if ins.exp_compr() => {
                visit(Visit::exact(
                    PACKED_DEPTH,
                    ins.pc,
                    Some(mem::packed_export_enable_supported(ins.exp_en())),
                    "-",
                ));
            }
            ExportTarget::Color if stage == Stage::Fragment && !no_write => {
                let verdict = if let Some(word) = color_format {
                    let format = crate::bits(word, ins.exp_target() * 4, 4) as u8;
                    Verdict::Exact(mem::mrt_format_supported(format))
                } else {
                    let mut domain = Projection {
                        fields: "SPI_SHADER_COL_FORMAT selected MRT nibble",
                        encodings: 16,
                        applicable_bits: 0,
                        pass_bits: 0,
                    };
                    for index in 0..16 {
                        domain.observe(index, Some(mem::mrt_format_supported(index)));
                    }
                    Verdict::Projected(domain)
                };
                visit(Visit {
                    site: COLOR_FORMAT,
                    operand: Some(u64::from(ins.pc)),
                    verdict,
                });
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::translate::{tests::cs_spec, translate};

    #[test]
    fn export_encodings_agree_with_the_emitter() {
        let end = 0xbf81_0000;
        let mut spec = cs_spec([1, 1, 1]);
        spec.stage = Stage::Fragment;
        spec.wave64 = false;
        let plan = crate::analysis::Plan::default();
        for target in 0..64 {
            let code = crate::decode_native_program(&[0xf800_000f | target << 4, 0, end]).unwrap();
            let mut rows = Vec::new();
            memory_exports(&code, Stage::Fragment, Some(0), |row| rows.push(row));
            let out = translate(&code, &plan, &spec).unwrap();
            let good = matches!(target, 0..=9 | 12..=16 | 20 | 32..=63);
            assert_eq!(rows[0], Visit::exact(TARGET, 0, Some(good), "-"));
            assert_eq!(
                out.warnings.iter().any(|w| w.contains(TARGET.refusal)),
                !good
            );
        }
        for en in 0..16 {
            let code = crate::decode_native_program(&[0xf800_0480 | en, 0, end]).unwrap();
            let mut rows = Vec::new();
            memory_exports(&code, Stage::Fragment, None, |row| rows.push(row));
            let out = translate(&code, &plan, &spec).unwrap();
            let pass = matches!(en, 0 | 3 | 12 | 15);
            assert_eq!(rows[1], Visit::exact(PACKED_DEPTH, 0, Some(pass), "-"));
            assert_eq!(
                out.warnings
                    .iter()
                    .any(|w| w.contains("mrtz compressed export")),
                !pass
            );
        }
        let code = crate::decode_native_program(&[0xf800_003f, 0, end]).unwrap();
        let shadow = |value| {
            let mut result = None;
            memory_exports(&code, Stage::Fragment, value, |row| {
                if row.site == COLOR_FORMAT {
                    result = Some(row.verdict);
                }
            });
            result.unwrap()
        };
        let Verdict::Projected(domain) = shadow(None) else {
            unreachable!()
        };
        for format in 0..16 {
            spec.mrt[3].export_format = format;
            let pass = domain.pass_bits >> format & 1 != 0;
            assert_eq!(shadow(Some(u32::from(format) << 12)), Verdict::Exact(pass));
            let out = translate(&code, &plan, &spec).unwrap();
            assert_eq!(
                out.warnings
                    .iter()
                    .any(|w| w.contains(COLOR_FORMAT.refusal)),
                !pass
            );
        }
    }

    /// `export_enable_empty_color_no_write`: the strict translation returns before it reads the colour format of an export with no
    /// enabled channel, so the audit asks no colour format of it (any of the 16 values), while an export with a channel is asked and
    /// agrees with the translation's `export_format_undefined`.
    #[test]
    fn a_no_write_export_is_asked_no_colour_format() {
        let mut spec = cs_spec([1, 1, 1]);
        spec.stage = Stage::Fragment;
        spec.wave64 = false;
        let plan = crate::analysis::Plan::default();
        for target in 0..8u32 {
            for en in 0..16u32 {
                for format in 0..16u8 {
                    spec.mrt[target as usize].export_format = format;
                    let code = crate::decode_native_program(&[0xf800_0000 | 1 << 11 | target << 4 | en, 0, 0xbf81_0000]).unwrap();
                    let mut rows = Vec::new();
                    memory_exports(&code, Stage::Fragment, None, |row| rows.push(row));
                    let asked = rows.iter().any(|row| row.site == COLOR_FORMAT);
                    assert_eq!(asked, en != 0, "target {target} EN={en:#x} format {format}");
                    let out = crate::translate::translate_for_stage(&code, &plan, &spec, crate::translate::SgFrame::Exact32, 32, false).unwrap();
                    let refused = out.warnings.iter().any(|w| w.contains(COLOR_FORMAT.refusal));
                    assert_eq!(refused, en != 0 && format > 9, "target {target} EN={en:#x} format {format}");
                }
            }
        }
    }
}
