use super::{Bounded, Site, Verdict, Visit};
use crate::{
    Ext, Inst, bits,
    translate::{
        alu::{DppControl, dpp_control},
        mem,
    },
};

const DPP_CONTROL: &Site = &Site {
    id: "site.d00edc223d43.1",
    refusal: "dpp_control_unsupported",
    source: "AMD RDNA2 ISA §13.3.9 DPP16 DPP_CTRL",
    stand_in: "V",
};

const LDS_SIZE: &Site = &Site {
    id: "site.ce03111b6624.1",
    refusal: "lds_size_over_limit",
    source: "Mesa gfx103 COMPUTE_PGM_RSRC2.LDS_SIZE[23:15]; AMD PAL gfx9Chip.h Gfx9LdsDwGranularity; RDNA2 ISA §2.3.1 LDS",
    stand_in: "V",
};

pub fn dpp(insts: &[Inst], mut visit: impl FnMut(Visit)) {
    for ins in insts {
        if let Ext::Dpp16(dword) = ins.ext {
            let ctrl = bits(dword, 8, 9);
            let pass = dpp_control(ctrl) != DppControl::Unsupported;
            let location = u64::from(ins.pc) << 32 | u64::from(ctrl);
            visit(Visit {
                site: DPP_CONTROL,
                operand: Some(location),
                verdict: Verdict::Exact(pass),
            });
        }
    }
}

pub fn lds_size(rsrc2: Option<u32>, mut visit: impl FnMut(Visit)) {
    let verdict = if let Some(word) = rsrc2 {
        Verdict::Exact(!mem::lds_over_limit(mem::lds_dwords(word)))
    } else {
        Verdict::Bounded(Bounded {
            fields: "COMPUTE_PGM_RSRC2.LDS_SIZE",
            max: 0x1ff,
            pass_through: mem::LDS_MAX_DWORDS / mem::LDS_UNIT_DWORDS,
        })
    };
    visit(Visit {
        site: LDS_SIZE,
        operand: rsrc2.map(|word| u64::from(bits(word, 15, 9))),
        verdict,
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::translate::{tests::cs_spec, translate};

    #[test]
    fn dpp_control_all_encodings_and_lds_interior_threshold_match_native() {
        let end = 0xbf81_0000;
        let plan = crate::analysis::Plan::default();
        let mut spec = cs_spec([32, 1, 1]);
        spec.wave64 = false;
        for ctrl in 0..512 {
            // V_MOV_B32 with its DPP16 SRC0 selector; full bank and row masks.
            let program =
                crate::decode_native_program(&[0x7e00_02fa, 0xff00_0000 | ctrl << 8, end]).unwrap();
            let mut replay = Vec::new();
            dpp(&program, |row| replay.push(row));
            assert_eq!(replay.len(), 1);
            assert_eq!(replay[0].operand, Some(u64::from(ctrl)));
            let out = translate(&program, &plan, &spec).unwrap();
            let pass = !out
                .warnings
                .iter()
                .any(|warning| warning.contains("unsupported DPP control"));
            assert_eq!(replay[0].verdict, Verdict::Exact(pass), "{ctrl:#x}");
        }

        let program = crate::decode_native_program(&[end]).unwrap();
        let shadow = |rsrc2| {
            let mut result = None;
            lds_size(rsrc2, |row| result = Some(row.verdict));
            result.unwrap()
        };
        let Verdict::Bounded(domain) = shadow(None) else {
            unreachable!()
        };
        assert_eq!(domain.max, 511);
        for field in 0..=511 {
            let pass = field <= domain.pass_through;
            assert_eq!(shadow(Some(field << 15)), Verdict::Exact(pass));
        }
        for (field, pass) in [
            (0, true),
            (1, true),
            (95, true),
            (96, true),
            (97, true),
            (128, true),
            (129, false),
            (511, false),
        ] {
            spec.cs_rsrc2 = field << 15;
            let out = translate(&program, &plan, &spec).unwrap();
            assert_eq!(
                out.warnings.iter().any(|w| w.contains(LDS_SIZE.refusal)),
                !pass
            );
        }
    }
}
