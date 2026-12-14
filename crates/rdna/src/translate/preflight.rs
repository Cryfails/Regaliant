//! CPU-only checks which can be visited without creating a SPIR-V builder.
//! Visitors use decoded instructions at known byte offsets.

use super::{ImageDim, NumClass, Spec, Stage, fmtplan, pops};
use crate::analysis::{Plan, ResKind};
use crate::{Enc, Inst, bits};

pub(super) fn empty_program(code: &[Inst]) -> bool {
    code.is_empty()
}

pub(super) fn missing_device_addresses(spec: &Spec) -> bool {
    (spec.gpu_loads != 0 || spec.gpu_res != 0) && !spec.addresses
}

pub(super) fn bad_resolved_resource(plan: &Plan, spec: &Spec, index: usize) -> bool {
    spec.gpu_res & (1u64 << index) != 0
        && (plan.resources[index].written || plan.resources[index].kind != ResKind::Buffer)
}

pub(super) fn resource(plan: &Plan, inst: &Inst) -> Option<(usize, Option<usize>)> {
    plan.inst_res.get(&inst.pc).copied()
}

// AMD RDNA2 ISA §13.8.1, FLAT LDS bit: transfer uses LDS instead of VGPRs.
pub(super) fn global_lds(inst: &Inst) -> bool {
    bits(inst.w0, 13, 1) != 0
}

// AMD RDNA2 ISA Tables 96 and 98: LDS is MUBUF bit 16. MTBUF uses that
// bit for OP[0]. TFE is bit 55 in both encodings.
pub fn buffer_lds_tfe(inst: &Inst) -> bool {
    (inst.enc == Enc::Mubuf && bits(inst.w0, 16, 1) != 0) || bits(inst.w1, 23, 1) != 0
}

// AMD RDNA2 ISA, MIMG instruction fields A16 and D16. The admitted subset
// here is the translator's capability, independent of the ISA's legal forms.
pub(super) fn image_packed_unsupported(name: &str, a16: bool, d16: bool) -> bool {
    (a16 || d16)
        && !matches!(
            name,
            "image_load" | "image_load_mip" | "image_store" | "image_store_mip"
        )
}

pub(super) fn pops_memory_order_bad(
    region: Option<pops::Region>,
    code: &[Inst],
    plan: &Plan,
    spec: &Spec,
) -> bool {
    region.is_some_and(|region| !region.preserves_memory(code, plan, spec))
}

pub(super) fn pops_memory_unoffered(uses_memory: bool, memory_model: bool) -> bool {
    uses_memory && !memory_model
}

pub(super) fn ring_batched(ring_writes: bool, spec: &Spec) -> bool {
    ring_writes && spec.batched
}

pub(super) fn fixed_batched(spec: &Spec) -> bool {
    spec.bindless && spec.batched
}

pub(super) fn wrap_unoffered(spec: &Spec) -> bool {
    spec.stage == Stage::Fragment
        && !spec.barycentric
        && !spec.bary_gs
        && !spec.ps_words.is_default()
        && spec.ps_words.cyl_wrap.iter().any(|&m| m != 0)
}

pub(super) fn uses_gds(code: &[Inst]) -> bool {
    code.iter().any(|inst| inst.enc == Enc::Ds && inst.ds_gds())
}

pub(super) fn write_marks(spec: &Spec, plan: &Plan) -> bool {
    spec.write_marks && plan.resources.iter().any(|res| res.written)
}

pub(super) fn debug_binding(spec: &Spec) -> bool {
    spec.dump.is_some() && spec.stage != Stage::Fragment
        || spec.outlier.is_some() && matches!(spec.stage, Stage::Vertex)
}

pub(super) fn requires_buffer_descriptor(spec: &Spec, plan: &Plan) -> bool {
    !spec.addresses
        && plan
            .resources
            .iter()
            .any(|res| matches!(res.kind, ResKind::Buffer | ResKind::Global))
}

pub(super) fn dynamic_texel_unaddressable(form: &fmtplan::FormatPlan, spec: &Spec) -> bool {
    form.texels.iter().any(|texel| texel.dynamic) && !(spec.bindless && spec.addresses)
}

pub(super) fn runtime_image_without_class(class: NumClass) -> bool {
    class == NumClass::Any
}

pub(super) fn image_class_unusable(class: NumClass, dim: ImageDim, agnostic: impl FnOnce() -> bool) -> bool {
    class == NumClass::Any && (dim == ImageDim::D3OrD2 || !agnostic())
}

pub(super) fn table_written(resource: &crate::analysis::Resource) -> bool {
    resource.written
}

pub(super) fn table_class_unusable(class: NumClass, bindless: bool) -> bool {
    class == NumClass::Any && !bindless
}

pub(super) fn table_dimension_unusable(dim: ImageDim, bindless: bool) -> bool {
    dim == ImageDim::D3OrD2 && bindless
}

pub(super) fn table_load(resource: &crate::analysis::Resource) -> Result<u32, &'static str> {
    resource.table.ok_or("image table without its load")
}

pub(super) fn image_spec(spec: &Spec, index: usize) -> Option<&super::ResSpec> {
    spec.resources.get(index).filter(|resource| matches!(resource, super::ResSpec::Image { .. }))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Guard {
    pub name: &'static str,
    pub operand: Option<u32>,
    pub pass: Option<bool>,
}

pub fn program(
    code: &[Inst],
    plan: Option<&Plan>,
    spec: Option<&Spec>,
    pops_memory_model: bool,
    mut visit: impl FnMut(Guard),
) {
    visit(Guard {
        name: "translation_empty_program",
        operand: None,
        pass: Some(!empty_program(code)),
    });
    visit(Guard {
        name: "translation_gpu_resolved_addresses",
        operand: None,
        pass: spec.map(|spec| !missing_device_addresses(spec)),
    });
    if let (Some(plan), Some(spec)) = (plan, spec) {
        for index in 0..plan.resources.len().min(64) {
            visit(Guard {
                name: "translation_gpu_resolved_resource",
                operand: Some(index as u32),
                pass: Some(!bad_resolved_resource(plan, spec, index)),
            });
        }
    } else {
        visit(Guard {
            name: "translation_gpu_resolved_resource",
            operand: None,
            pass: None,
        });
    }
    let mut check = |name, pass| {
        visit(Guard {
            name,
            operand: None,
            pass,
        })
    };
    check(
        super::CYL_WRAP_UNOFFERED,
        spec.map(|spec| !wrap_unoffered(spec)),
    );
    check(
        "layout_fixed_unsupported:batched",
        spec.map(|spec| !fixed_batched(spec)),
    );
    check(
        "layout_fixed_unsupported:gds",
        spec.map(|spec| !spec.bindless || !uses_gds(code)),
    );
    check(
        "layout_fixed_unsupported:debug",
        spec.map(|spec| !spec.bindless || !debug_binding(spec)),
    );
    check(
        "layout_fixed_unsupported:marks",
        plan.zip(spec)
            .map(|(plan, spec)| !spec.bindless || !write_marks(spec, plan)),
    );
    check(
        "layout_fixed_unsupported:buffer_descriptor",
        plan.zip(spec)
            .map(|(plan, spec)| !spec.bindless || !requires_buffer_descriptor(spec, plan)),
    );
    // POPS can remove its wait sequence. A failed POPS proof leaves the
    // emission-specific ring and resource predicates open after that point.
    let pops = spec.map(|spec| pops::prepare(code, spec));
    let region = pops
        .as_ref()
        .and_then(|result| result.as_ref().ok())
        .copied();
    check(
        "translation_pops_sequence",
        pops.as_ref().map(Result::is_ok),
    );
    check(
        pops::WAIT_SEQUENCE,
        plan.zip(spec)
            .zip(region)
            .map(|((plan, spec), region)| !pops_memory_order_bad(region, code, plan, spec)),
    );
    check(
        pops::MEMORY_UNOFFERED,
        region.map(|region| {
            !pops_memory_unoffered(
                region.is_some_and(pops::Region::uses_memory),
                pops_memory_model,
            )
        }),
    );
    if let (Some(plan), Some(spec), Some(region)) = (plan, spec, region) {
        let code_after = region.map(|region| region.body(code));
        let code = code_after.as_deref().unwrap_or(code);
        let ring = spec.bindless
            && plan.resources.iter().any(|res| {
                res.kind == ResKind::ImageTable || (spec.addresses && super::unproven_global(res))
            })
            || super::buffer_ring(plan, spec);
        check("translation_ring_batched", Some(!ring_batched(ring, spec)));
        if spec.resources.iter().any(|res| {
            matches!(
                res,
                super::ResSpec::Buffer {
                    format: super::FORMAT_NATIVE,
                    ..
                }
            )
        }) {
            match fmtplan::format_plan(code, plan, spec.stage == Stage::Vertex) {
                Ok(form) => {
                    check("translation_format_plan", Some(true));
                    check(
                        fmtplan::refusal::TEXEL_OFFSET_NOT_ELEMENT,
                        Some(!dynamic_texel_unaddressable(&form, spec)),
                    );
                    for attr in form.attrs {
                        let pass = !spec
                            .vertex_input_limit
                            .is_some_and(|limit| attr.past(limit))
                            || (spec.bindless && spec.addresses);
                        visit(Guard {
                            name: fmtplan::refusal::VERTEX_INPUT_OVER_LIMIT,
                            operand: Some(attr.pc),
                            pass: Some(pass),
                        });
                    }
                }
                Err(reason) => check(reason, Some(false)),
            }
        }
    }
}

/// Check siblings even when a preceding instruction could not lower. These
/// checks read the instruction and, for a resource lookup, the actual plan.
/// Lowering-dependent guards remain open when their inputs were never built.
pub fn instruction(inst: &Inst, plan: Option<&Plan>, mut visit: impl FnMut(Guard)) {
    let name = inst.name().unwrap_or("");
    let mut check = |name, pass| {
        visit(Guard {
            name,
            operand: Some(inst.pc),
            pass,
        })
    };
    let mapped = || plan.map(|p| resource(p, inst).is_some());
    match inst.enc {
        Enc::Flat | Enc::Scratch => check("translation_flat_scratch_unsupported", Some(false)),
        Enc::Global => {
            check(
                "translation_global_lds_unsupported",
                Some(!global_lds(inst)),
            );
            if !global_lds(inst) {
                check("translation_global_resource", mapped());
            }
        }
        Enc::Mubuf | Enc::Mtbuf => {
            check("translation_buffer_resource", mapped());
            check(
                "translation_buffer_lds_tfe_unsupported",
                Some(!buffer_lds_tfe(inst)),
            );
        }
        Enc::Mimg => {
            check("translation_image_resource", mapped());
            check(
                "image_a16_d16_unsupported",
                Some(!image_packed_unsupported(
                    name,
                    inst.mimg_a16(),
                    inst.mimg_d16(),
                )),
            );
        }
        Enc::Smem if name.starts_with("s_buffer_load") => {
            check("translation_scalar_buffer_resource", mapped())
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::translate::{SgFrame, tests::cs_spec, translate_for_stage};

    #[test]
    fn visits_later_instruction_when_an_earlier_resource_error_stops_lowering() {
        // AMD RDNA2 ISA, MUBUF and FLAT encodings. GFX10 FLAT segment 2
        // selects GLOBAL, and LDS (bit 13) redirects the access to LDS.
        let code =
            crate::decode_native_program(&[0xe000_0000, 0, 0xdc00_a000, 0, 0xbf81_0000]).unwrap();
        let plan = Plan::default();
        let mut checks = Vec::new();
        for inst in &code {
            instruction(inst, Some(&plan), |check| checks.push(check));
        }
        let has = |name, operand, pass| {
            checks.contains(&Guard {
                name,
                operand: Some(operand),
                pass: Some(pass),
            })
        };
        assert!(has("translation_buffer_resource", 0, false));
        assert!(has("translation_global_lds_unsupported", 8, false));
        let spec = cs_spec([1, 1, 1]);
        let error = translate_for_stage(&code, &plan, &spec, SgFrame::Exact32, 32, false)
            .err()
            .unwrap();
        assert!(error.contains("buffer op without resource"), "{error}");
        let control =
            translate_for_stage(&code[1..], &plan, &spec, SgFrame::Exact32, 32, false).unwrap();
        assert!(
            control
                .warnings
                .iter()
                .any(|s| s.contains("with the LDS bit")),
            "{:?}",
            control.warnings
        );
    }

    #[test]
    fn missing_plan_proof_preserves_the_executed_resource_predicate() {
        let inst = crate::decode(&[0xe000_0000, 0], 0).unwrap();
        let outcomes = |plan| {
            let mut result = Vec::new();
            instruction(&inst, plan, |check| result.push(check));
            result
        };
        let blocked = outcomes(None);
        let no_resource = Plan::default();
        let mut mapped = Plan::default();
        mapped.inst_res.insert(inst.pc, (0, None));
        let fail = outcomes(Some(&no_resource));
        let pass = outcomes(Some(&mapped));
        assert_eq!(blocked[0].pass, None);
        assert_eq!(fail[0].pass, Some(false));
        assert_eq!(pass[0].pass, Some(true));
        assert_eq!(blocked[1..], fail[1..]);
        assert_eq!(blocked[1..], pass[1..]);
    }

    #[test]
    fn buffer_flags_distinguish_mtbuf_opcode_from_mubuf_lds() {
        let mtbuf_xy = (0x3a << 26) | (62 << 19) | (5 << 16);
        let mubuf = (0x38 << 26) | (0xc << 18);
        let lds = 1 << 16;
        let tfe = 1 << 23;
        for (w0, w1, name, accepted) in [
            (mtbuf_xy, 0, "tbuffer_store_format_xy", true),
            (mtbuf_xy, tfe, "tbuffer_store_format_xy", false),
            (mubuf, 0, "buffer_load_dword", true),
            (mubuf | lds, 0, "buffer_load_dword", false),
            (mubuf, tfe, "buffer_load_dword", false),
        ] {
            let inst = crate::decode(&[w0, w1], 0).unwrap();
            assert_eq!(inst.base_name(), Some(name));
            let mut seen = None;
            instruction(&inst, None, |guard| {
                if guard.name == "translation_buffer_lds_tfe_unsupported" {
                    seen = guard.pass;
                }
            });
            assert_eq!(seen, Some(accepted), "{name} {w0:#x} {w1:#x}");
        }
    }

    #[test]
    fn operand_bits_are_exhaustive_and_a_late_independent_failure_is_visible() {
        for bits in 0..4 {
            let flat_global =
                crate::decode(&[0xdc00_8000 | (bits & 1) << 13, bits << 23], 0).unwrap();
            assert_eq!(global_lds(&flat_global), bits & 1 != 0);
            let buffer =
                crate::decode(&[0xe000_0000 | (bits & 1) << 16, (bits >> 1) << 23], 0).unwrap();
            assert_eq!(buffer_lds_tfe(&buffer), bits != 0);
            for name in [
                "image_load",
                "image_load_mip",
                "image_store",
                "image_store_mip",
                "image_sample",
                "image_atomic_add",
            ] {
                let packed_memory = !matches!(name, "image_sample" | "image_atomic_add");
                assert_eq!(
                    image_packed_unsupported(name, bits & 1 != 0, bits & 2 != 0),
                    bits != 0 && !packed_memory
                );
            }
        }
        let words = [0xbf80_0000, 0xbf80_0000, 0xd400_0000];
        let mut seen = Vec::new();
        let result = crate::visit_native_program(&words, |inst| seen.push(inst.pc));
        assert!(result.is_err(), "{seen:?}");
        assert_eq!(seen, [0, 4]);
    }
}
