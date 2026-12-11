use super::{Site, Verdict, Visit};
use crate::{
    Inst,
    analysis::{Plan, ResKind},
    translate::{self, ImageDim, NumClass, ResSpec, Spec, preflight},
};

const IMAGE: &str = "AMD RDNA2 ISA §8.2.6 Table 45 image resource; Vulkan SPIR-V OpTypeImage sampled type and dimensions";
const TABLE: &str =
    "AMD RDNA2 ISA §§7.1 and 8.2.6 scalar loads and image resources; translator Plan table origin";

const fn site(id: &'static str, refusal: &'static str, source: &'static str) -> Site {
    Site {
        id,
        refusal,
        source,
        stand_in: "P",
    }
}

const DYNAMIC_CLASS: &Site = &site(
    "site.a6e25b9f7e42.1",
    "image_runtime_dimension_class_unproved",
    IMAGE,
);
const IMAGE_CLASS: &Site = &site("site.138671b9a755.1", "image_class_agnostic_refused", IMAGE);
const TABLE_WRITTEN: &Site = &site(
    "site.73ffe8423270.1",
    "image_table_storage_unsupported",
    TABLE,
);
const TABLE_CLASS: &Site = &site(
    "site.991d33a4b47b.1",
    "image_table_class_agnostic_refused",
    TABLE,
);
const TABLE_DIMENSION: &Site = &site(
    "site.6f896665b435.1",
    "image_table_dynamic_dimension_refused",
    TABLE,
);
const BINDLESS_TABLE_LOAD: &Site = &site("site.1cf622f1172a.1", "image_table_load_unproved", TABLE);
const PUSH_TABLE_LOAD: &Site = &site("site.1cf622f1172a.2", "image_table_load_unproved", TABLE);
const IMAGE_SPECIALIZATION: &Site = &site(
    "site.b126851277fc.1",
    "image_specialization_unproved",
    IMAGE,
);

/// Descriptor layout checks read the same plan and specialization used in
/// binding declaration. Each table term is independent of the first error
/// in the other terms. This visitor does not create SPIR-V bindings.
pub fn resource_layout(
    code: &[Inst],
    plan: &Plan,
    spec: Option<&Spec>,
    mut visit: impl FnMut(Visit),
) {
    let agnostic = spec
        .filter(|spec| {
            spec.resources.iter().any(|r| {
                matches!(
                    r,
                    ResSpec::Image {
                        class: NumClass::Any,
                        ..
                    }
                )
            })
        })
        // The scalar POPS wait proof cannot remove an image access.
        .map(|_| translate::class_agnostic_images(code, plan));
    for (index, resource) in plan.resources.iter().enumerate() {
        let kind = resource.kind;
        if !matches!(kind, ResKind::Image | ResKind::ImageTable) {
            continue;
        }
        let mut report = |site, verdict| {
            visit(Visit {
                site,
                operand: Some(index as u64),
                verdict,
            })
        };
        let Some(spec) = spec else {
            report(
                IMAGE_SPECIALIZATION,
                Verdict::Residual("image_specialization_operands_unproved"),
            );
            if kind == ResKind::ImageTable {
                report(
                    TABLE_WRITTEN,
                    Verdict::Assumed {
                        pass: !preflight::table_written(resource),
                        proof: "image_table_specialization_available",
                    },
                );
            }
            continue;
        };
        let specialization = preflight::image_spec(spec, index);
        report(
            IMAGE_SPECIALIZATION,
            Verdict::Exact(specialization.is_some()),
        );
        let Some(&ResSpec::Image { dim, class, .. }) = specialization else {
            continue;
        };
        if kind == ResKind::ImageTable {
            report(
                TABLE_WRITTEN,
                Verdict::Exact(!preflight::table_written(resource)),
            );
            report(
                TABLE_CLASS,
                Verdict::Exact(!preflight::table_class_unusable(class, spec.bindless)),
            );
            if spec.bindless {
                report(
                    TABLE_DIMENSION,
                    Verdict::Exact(!preflight::table_dimension_unusable(dim, true)),
                );
            }
            let site = if spec.bindless {
                BINDLESS_TABLE_LOAD
            } else {
                PUSH_TABLE_LOAD
            };
            report(
                site,
                Verdict::Exact(preflight::table_load(resource).is_ok()),
            );
        } else if dim == ImageDim::D3OrD2 && !resource.written {
            report(
                DYNAMIC_CLASS,
                Verdict::Exact(!preflight::runtime_image_without_class(class)),
            );
        } else {
            let proven = agnostic.as_ref().is_some_and(|ids| ids.contains(&index));
            report(
                IMAGE_CLASS,
                Verdict::Exact(!preflight::image_class_unusable(class, dim, || proven)),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::translate::{tests::cs_spec, translate};

    fn output(code: &[Inst], plan: &Plan, spec: &Spec, site: &Site) -> Verdict {
        let mut facts = None;
        resource_layout(code, plan, Some(spec), |row| {
            if row.site == site {
                assert!(facts.replace(row.verdict).is_none());
            }
        });
        facts.unwrap_or_else(|| panic!("no {site:?}"))
    }

    #[test]
    fn resource_layout_retains_all_independent_image_terms_after_first_error() {
        let code = crate::decode_native_program(&[0xf000_0108, 0, 0xbf81_0000]).unwrap();
        let plan = crate::analysis::analyze(&code, 8, 0);
        let mut spec = cs_spec([1, 1, 1]);
        spec.user_sgprs = 8;
        assert_eq!(plan.resources.len(), 1);
        assert_eq!(
            output(&code, &plan, &spec, IMAGE_SPECIALIZATION),
            Verdict::Exact(false)
        );
        assert!(
            translate(&code, &plan, &spec)
                .err()
                .unwrap()
                .contains("has no specialization")
        );
        for class in [
            NumClass::Float,
            NumClass::Sint,
            NumClass::Uint,
            NumClass::Any,
        ] {
            spec.resources = vec![ResSpec::Image {
                dim: ImageDim::D3OrD2,
                class,
                depth: false,
            }];
            assert_eq!(
                output(&code, &plan, &spec, IMAGE_SPECIALIZATION),
                Verdict::Exact(true)
            );
            let pass = class != NumClass::Any;
            assert_eq!(
                output(&code, &plan, &spec, DYNAMIC_CLASS),
                Verdict::Exact(pass)
            );
            let translated = translate(&code, &plan, &spec);
            if pass {
                assert!(translated.is_ok(), "{:?}", translated.err());
            } else {
                assert!(
                    translated
                        .err()
                        .unwrap()
                        .contains("class-agnostic spec on a run-time dimension")
                );
            }
        }

        // The same synthetic table declaration first fails storage. Its
        // known number class and absent load are still visible to the replay.
        let mut table = plan.clone();
        table.resources[0].kind = ResKind::ImageTable;
        table.resources[0].written = true;
        spec.resources = vec![ResSpec::Image {
            dim: ImageDim::D2,
            class: NumClass::Any,
            depth: false,
        }];
        assert_eq!(
            output(&code, &table, &spec, TABLE_WRITTEN),
            Verdict::Exact(false)
        );
        assert_eq!(
            output(&code, &table, &spec, TABLE_CLASS),
            Verdict::Exact(false)
        );
        assert_eq!(
            output(&code, &table, &spec, PUSH_TABLE_LOAD),
            Verdict::Exact(false)
        );
        assert!(
            translate(&code, &table, &spec)
                .err()
                .unwrap()
                .contains("storage tables unsupported")
        );
        table.resources[0].written = false;
        assert_eq!(
            output(&code, &table, &spec, TABLE_WRITTEN),
            Verdict::Exact(true)
        );
        assert!(
            translate(&code, &table, &spec)
                .err()
                .unwrap()
                .contains("class-agnostic spec on a table")
        );
        spec.resources = vec![ResSpec::Image {
            dim: ImageDim::D2,
            class: NumClass::Float,
            depth: false,
        }];
        assert_eq!(
            output(&code, &table, &spec, TABLE_CLASS),
            Verdict::Exact(true)
        );
        assert_eq!(
            translate(&code, &table, &spec).err().as_deref(),
            Some("image table without its load")
        );
        table.resources[0].table = Some(0);
        assert_eq!(
            output(&code, &table, &spec, PUSH_TABLE_LOAD),
            Verdict::Exact(true)
        );
    }
}
