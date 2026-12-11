use super::{Projection, Site, Verdict, Visit};
use crate::{
    Enc, Inst,
    translate::posexport::{self, Layout, Vector},
};

const COMPRESSED: &Site = &Site {
    id: "site.4d4f2f99cbe6.1",
    refusal: "export_pos_compressed",
    source: "AMD RDNA2 ISA Table 106, EXP COMPR and TARGET",
    stand_in: "V",
};
const VECTOR: &Site = &Site {
    id: "site.dcbed3d88a89.1",
    refusal: "export_pos_unconsumed",
    source: "AMD RDNA2 ISA Table 106, EXP TARGET; Mesa gfx103 PA_CL_VS_OUT_CNTL vector enables",
    stand_in: "V",
};
const CHANNEL: &Site = &Site {
    id: "site.ea6acfba2747.1",
    refusal: "export_pos_channel_disabled",
    source: "AMD RDNA2 ISA Table 106, EXP EN; Mesa gfx103 PA_CL_VS_OUT_CNTL; operand=(pc<<4)|output, distances=0..7, point-size=8, layer=9, viewport=10",
    stand_in: "V",
};

fn projected(
    fields: &'static str,
    encodings: u8,
    mut check: impl FnMut(u8) -> Option<bool>,
) -> Verdict {
    let mut domain = Projection {
        fields,
        encodings,
        applicable_bits: 0,
        pass_bits: 0,
    };
    for index in 0..encodings {
        domain.observe(index, check(index));
    }
    Verdict::Projected(domain)
}

const VECTOR_FIELDS: &str =
    "PA_CL_VS_OUT_CNTL, index=MISC_VEC_ENA+2*CCDIST0_VEC_ENA+4*CCDIST1_VEC_ENA";
const CHANNEL_FIELDS: &str = "PA_CL_VS_OUT_CNTL, index=MISC_VEC_ENA+2*CCDIST0_VEC_ENA+4*CCDIST1_VEC_ENA+8*output_enabled; distance enabled iff corresponding CLIP_DIST_ENA|CULL_DIST_ENA";

#[derive(Clone, Copy)]
enum Output {
    Distance(u32),
    PointSize,
    Layer,
    Viewport,
}

impl Output {
    fn index(self) -> u32 {
        match self {
            Self::Distance(slot) => slot,
            Self::PointSize => 8,
            Self::Layer => 9,
            Self::Viewport => 10,
        }
    }

    fn channel(self) -> u32 {
        match self {
            Self::Distance(slot) => slot % 4,
            Self::PointSize => 0,
            Self::Layer | Self::Viewport => 2,
        }
    }

    fn vector(self) -> Vector {
        match self {
            Self::Distance(slot) => Layout::distance_vector(slot),
            _ => Vector::Misc,
        }
    }

    fn enabled(self, layout: Layout) -> bool {
        match self {
            Self::Distance(slot) => layout.slots() >> slot & 1 != 0,
            Self::PointSize => layout.point_size(),
            Self::Layer => layout.layer(),
            Self::Viewport => layout.viewport(),
        }
    }

    fn bit(self) -> u32 {
        1 << match self {
            Self::Distance(slot) => slot,
            Self::PointSize => 16,
            Self::Layer => 18,
            Self::Viewport => 19,
        }
    }
}

fn channels() -> impl Iterator<Item = Output> {
    (0..8)
        .map(Output::Distance)
        .chain([Output::PointSize, Output::Layer, Output::Viewport])
}

pub fn position_exports(code: &[Inst], word: Option<u32>, mut visit: impl FnMut(Visit)) {
    let layout = word.map(Layout::of);
    for ins in code {
        if ins.enc != Enc::Exp {
            continue;
        }
        let target = ins.exp_target();
        if !(posexport::POS1..posexport::POS4).contains(&target) {
            continue;
        }
        let uncompressed = posexport::uncompressed_position(ins);
        visit(Visit::exact(COMPRESSED, ins.pc, Some(uncompressed), "-"));
        if !uncompressed {
            continue;
        }
        let verdict = layout.map_or_else(
            || {
                projected(VECTOR_FIELDS, 8, |index| {
                    Some(
                        Layout::of(u32::from(index) << 21)
                            .vector_at(target)
                            .is_some(),
                    )
                })
            },
            |layout| Verdict::Exact(layout.vector_at(target).is_some()),
        );
        visit(Visit {
            site: VECTOR,
            operand: Some(u64::from(ins.pc)),
            verdict,
        });
        for output in channels() {
            let pass = posexport::position_channel_enabled(ins.exp_en(), output.channel());
            let applies = |layout: Layout| {
                (layout.vector_at(target) == Some(output.vector()) && output.enabled(layout))
                    .then_some(pass)
            };
            let verdict = if let Some(layout) = layout {
                let Some(pass) = applies(layout) else {
                    continue;
                };
                Verdict::Exact(pass)
            } else {
                projected(CHANNEL_FIELDS, 16, |index| {
                    let mut word = u32::from(index & 7) << 21;
                    if index & 8 != 0 {
                        word |= output.bit();
                    }
                    applies(Layout::of(word))
                })
            };
            visit(Visit {
                site: CHANNEL,
                operand: Some(u64::from(ins.pc) << 4 | u64::from(output.index())),
                verdict,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::translate::{Stage, tests::cs_spec, translate};

    #[test]
    fn position_export_uses_the_same_target_and_channel_predicates_as_native() {
        for target in 13..16 {
            for vectors in 0..8 {
                for en in 0..16 {
                    let words = [0xf800_0000 | target << 4 | en, 0, 0xbf81_0000];
                    let code = crate::decode_native_program(&words).unwrap();
                    let layout = Layout::of(vectors << 21 | 1 << 18 | 1 << 16 | 0x11);
                    let mut native = cs_spec([1, 1, 1]);
                    native.stage = Stage::Vertex;
                    native.vs_out = Some(layout.0);
                    let out = translate(&code, &crate::analysis::Plan::default(), &native).unwrap();
                    let warned =
                        |reason| out.warnings.iter().any(|warning| warning.contains(reason));
                    let mut rows = Vec::new();
                    position_exports(&code, Some(layout.0), |row| rows.push(row));
                    let mut projected = Vec::new();
                    position_exports(&code, None, |row| projected.push(row));
                    assert_eq!(rows[1].verdict, Verdict::Exact(!warned(VECTOR.refusal)));
                    assert_eq!(
                        rows.iter()
                            .any(|row| row.site == CHANNEL && row.verdict == Verdict::Exact(false)),
                        warned(CHANNEL.refusal)
                    );
                    for row in rows
                        .iter()
                        .filter(|row| row.site == VECTOR || row.site == CHANNEL)
                    {
                        let shadow = projected
                            .iter()
                            .find(|probe| (probe.site, probe.operand) == (row.site, row.operand))
                            .unwrap();
                        let Verdict::Projected(domain) = shadow.verdict else {
                            unreachable!()
                        };
                        let index = if row.site == CHANNEL {
                            vectors | 8
                        } else {
                            vectors
                        };
                        assert_ne!(domain.applicable_bits >> index & 1, 0);
                        assert_eq!(
                            row.verdict,
                            Verdict::Exact(domain.pass_bits >> index & 1 != 0)
                        );
                    }
                }
            }
        }
        let words = [0xf800_04df, 0, 0xbf81_0000];
        let code = crate::decode_native_program(&words).unwrap();
        let mut spec = cs_spec([1, 1, 1]);
        spec.stage = Stage::Vertex;
        spec.vs_out = Some(1 << 21);
        let out = translate(&code, &crate::analysis::Plan::default(), &spec).unwrap();
        assert!(out.warnings.iter().any(|w| w.contains(COMPRESSED.refusal)));
        let mut rows = Vec::new();
        position_exports(&code, None, |row| rows.push(row));
        assert_eq!(rows, [Visit::exact(COMPRESSED, 0, Some(false), "-")]);
    }
}
