use super::{Projection, Site, Verdict, Visit};
use crate::{
    Enc, Inst,
    analysis::Plan,
    translate::{ResSpec, Spec, Stage, mem, preflight},
};

const INSTRUCTION: &str =
    "AMD RDNA2 ISA §§8.2.5, 12.16 and 13.7.1, MIMG sampler opcode and operands";
const RESOURCE: &str =
    "AMD RDNA2 ISA §§8.2.6–8.2.7, image and sampler resources; Vulkan SPIR-V OpTypeImage";

const fn site(
    id: &'static str,
    refusal: &'static str,
    source: &'static str,
    stand_in: &'static str,
) -> Site {
    Site {
        id,
        refusal,
        source,
        stand_in,
    }
}

const SAMPLER: &Site = &site(
    "site.5ae30768ff03.1",
    "sample_without_sampler",
    RESOURCE,
    "P",
);
const COLOR_COMPARE: &Site = &site(
    "site.0a889012479c.1",
    "color_compare_image_dimension_unsupported",
    RESOURCE,
    "V",
);
const CUBE_DIM: &Site = &site(
    "site.00906242669f.1",
    "cube_image_sample_dim_mismatch",
    INSTRUCTION,
    "V",
);
const QUERY_STAGE: &Site = &site(
    "site.da375c805373.1",
    "image_get_lod_outside_fragment",
    "Vulkan SPIR-V OpImageQueryLod Fragment execution; RDNA2 ISA IMAGE_GET_LOD",
    "V",
);
const OFFSET: &Site = &site(
    "site.28f1faa3340c.1",
    "sample_offset_on_non_2d_image",
    RESOURCE,
    "V",
);
const GATHER_OFFSET: &Site = &site(
    "site.28f1faa3340c.2",
    "gather_offset_on_non_2d_image",
    RESOURCE,
    "V",
);
const CLAMP: &Site = &site(
    "site.6466ec1eb0ca.1",
    "min_lod_clamp_unmodelled",
    INSTRUCTION,
    "V",
);

const VIEWS: [crate::translate::ImageDim; 9] = {
    use crate::translate::ImageDim::*;
    [
        D1,
        D2,
        D3,
        Cube,
        D1Array,
        D2Array,
        D2Msaa,
        D2MsaaArray,
        CubeArray,
    ]
};

fn project(
    fields: &'static str,
    encodings: u8,
    mut passes: impl FnMut(u8) -> Option<bool>,
) -> Verdict {
    let mut domain = Projection {
        fields,
        encodings,
        applicable_bits: 0,
        pass_bits: 0,
    };
    for index in 0..encodings {
        domain.observe(index, passes(index));
    }
    Verdict::Projected(domain)
}

fn view_rule(
    view: Option<(crate::translate::ImageDim, bool)>,
    pass: impl Fn(crate::translate::ImageDim, bool) -> Option<bool>,
) -> Verdict {
    use crate::translate::ImageDim::*;
    match view {
        Some((D3OrD2, depth)) => project("proved 3D-or-2D view, index=0:3D,1:2D", 2, |index| {
            pass(if index == 0 { D3 } else { D2 }, depth)
        }),
        Some((dim, depth)) => pass(dim, depth).map_or(
            Verdict::NotApplicable("bound_view_does_not_use_rule"),
            Verdict::Exact,
        ),
        None => project(
            "image view classes, index=(view 1D,2D,3D,cube,1D-array,2D-array,2D-MSAA,2D-MSAA-array,cube-array)+9*depth",
            18,
            |index| pass(VIEWS[(index % 9) as usize], index >= 9),
        ),
    }
}

pub fn sampler_checks(
    code: &[Inst],
    stage: Stage,
    plan: Option<&Plan>,
    spec: Option<&Spec>,
    mut visit: impl FnMut(Visit),
) {
    for i in code {
        let Some(name) = i.name() else { continue };
        if i.enc != Enc::Mimg
            || !(name.starts_with("image_sample")
                || name.starts_with("image_gather4")
                || name == "image_get_lod")
        {
            continue;
        }
        if preflight::image_packed_unsupported(name, i.mimg_a16(), i.mimg_d16()) {
            continue;
        }
        let m = mem::sample_operands(name);
        let idim = mem::inst_dim(i.mimg_dim());
        let binding = plan.and_then(|plan| preflight::resource(plan, i));
        let view = spec
            .zip(binding)
            .and_then(|(spec, (index, _))| preflight::image_spec(spec, index));
        let view = match view {
            Some(ResSpec::Image { dim, depth, .. }) => Some((*dim, *depth)),
            _ => None,
        };
        let mut row = |site, verdict| {
            visit(Visit {
                site,
                operand: Some(u64::from(i.pc)),
                verdict,
            })
        };
        row(
            SAMPLER,
            binding.map_or(
                Verdict::Residual("image_sampler_binding_unproved"),
                |(_, sampler)| Verdict::Exact(sampler.is_some()),
            ),
        );
        if m.get_lod {
            row(QUERY_STAGE, Verdict::Exact(mem::sample_lod_stage(stage)));
        } else {
            row(
                CLAMP,
                Verdict::Exact(!mem::sample_ignores_clamp(m.clamp, m.lod)),
            );
        }
        if m.compare && !m.get_lod {
            row(
                COLOR_COMPARE,
                view_rule(view, |dim, depth| {
                    let manual = mem::sample_color_compare(m.compare, depth, m.get_lod, dim);
                    Some(!mem::sample_ignores_color_compare(
                        m.compare, depth, manual, m.get_lod,
                    ))
                }),
            );
        }
        row(
            CUBE_DIM,
            view_rule(view, |dim, _| {
                mem::is_cube(dim).then(|| !mem::sample_cube_dimension_mismatch(idim))
            }),
        );
        if m.offset && !m.get_lod {
            let site = if m.gather { GATHER_OFFSET } else { OFFSET };
            row(
                site,
                view_rule(view, |dim, _| Some(mem::sample_offset_allowed(dim))),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::translate::{ImageDim, NumClass, tests::cs_spec, translate};

    fn program(name: &str, dim: u32) -> Vec<Inst> {
        let op = crate::tables::MIMG
            .iter()
            .find(|(_, names)| names.split('/').next() == Some(name))
            .unwrap()
            .0;
        let op = u32::from(op);
        let words = [
            0xf000_0100 | (op & 127) << 18 | (op >> 7) | dim << 3,
            2 << 21,
            0xbf81_0000,
        ];
        crate::decode_native_program(&words).unwrap()
    }

    #[test]
    fn sampled_view_terms_use_the_same_dimensions_and_opcode_fields_as_native() {
        let mut spec = cs_spec([1, 1, 1]);
        spec.stage = Stage::Fragment;
        spec.wave64 = false;
        spec.user_sgprs = 12;
        for (name, site, good_dim, bad_dim, warning) in [
            (
                "image_sample_c",
                COLOR_COMPARE,
                ImageDim::D2,
                ImageDim::D3,
                "depth comparison on a color",
            ),
            (
                "image_sample_o",
                OFFSET,
                ImageDim::D2,
                ImageDim::D3,
                "sample offset on non-2D image ignored",
            ),
            (
                "image_gather4_o",
                GATHER_OFFSET,
                ImageDim::D2,
                ImageDim::D3,
                "sample offset on non-2D image ignored",
            ),
        ] {
            let code = program(name, 1);
            let plan = crate::analysis::analyze(&code, 12, 0);
            let mut projected = Vec::new();
            sampler_checks(&code, Stage::Fragment, Some(&plan), None, |row| {
                projected.push(row)
            });
            let Verdict::Projected(domain) = projected
                .iter()
                .find(|row| row.site == site)
                .unwrap()
                .verdict
            else {
                unreachable!()
            };
            assert_eq!(domain.encodings, 18);
            for (dim, pass) in [(good_dim, true), (bad_dim, false)] {
                spec.resources = vec![
                    ResSpec::Image {
                        dim,
                        class: NumClass::Float,
                        depth: false,
                    },
                    ResSpec::Sampler,
                ];
                let mut facts = Vec::new();
                sampler_checks(&code, Stage::Fragment, Some(&plan), Some(&spec), |row| {
                    facts.push(row)
                });
                assert!(
                    facts
                        .iter()
                        .any(|row| row.site == site && row.verdict == Verdict::Exact(pass)),
                    "{facts:?}"
                );
                let out = translate(&code, &plan, &spec).unwrap();
                assert_eq!(
                    out.warnings.iter().any(|w| w.contains(warning)),
                    !pass,
                    "{out_warnings:?}",
                    out_warnings = out.warnings
                );
            }
        }
        for dim in 0..8 {
            let code = program("image_sample", dim);
            let plan = crate::analysis::analyze(&code, 12, 0);
            spec.resources = vec![
                ResSpec::Image {
                    dim: ImageDim::Cube,
                    class: NumClass::Float,
                    depth: false,
                },
                ResSpec::Sampler,
            ];
            let mut facts = Vec::new();
            sampler_checks(&code, Stage::Fragment, Some(&plan), Some(&spec), |row| {
                facts.push(row)
            });
            assert!(
                facts
                    .iter()
                    .any(|row| row.site == CUBE_DIM && row.verdict == Verdict::Exact(dim == 3))
            );
            // Only lower the normal cube and a 3D-encoded neighbor. The
            // other forms witness the raw instruction predicate above.
            if matches!(dim, 2 | 3) {
                let out = translate(&code, &plan, &spec).unwrap();
                assert_eq!(
                    out.warnings
                        .iter()
                        .any(|w| w.contains("cube image sampled with dim")),
                    dim != 3
                );
            }
        }
    }
}
