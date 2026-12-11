use super::{Site, Verdict, Visit};
use crate::{
    Inst,
    analysis::{Plan, ResKind},
    translate::{export_class, fmtplan, pops, preflight::Guard},
};

const BUFFER: &str = "AMD RDNA2 ISA §§8.1, 13.6, MUBUF and MTBUF buffer encodings";
const IMAGE: &str = "AMD RDNA2 ISA §§8.2, 13.7.1, MIMG instruction and resource encodings";
const SCALAR: &str = "AMD RDNA2 ISA §§7.1, 13.2.1, scalar buffer resource and SMEM";
const GLOBAL: &str = "AMD RDNA2 ISA Table 102, GLOBAL and FLAT operand fields";
const POPS: &str =
    "AMD RDNA2 ISA §5.8 POPS instructions and Vulkan VK_EXT_fragment_shader_interlock";

const fn site(id: &'static str, refusal: &'static str, source: &'static str) -> Site {
    Site {
        id,
        refusal,
        source,
        stand_in: "V",
    }
}

const FLAT_FORM: &Site = &site(
    "site.b96d22d31596.1",
    "translation_flat_scratch_unsupported",
    GLOBAL,
);
const GLOBAL_LDS: &Site = &site(
    "site.18f14f4b193c.1",
    "translation_global_lds_unsupported",
    GLOBAL,
);
const GLOBAL_RESOURCE: &Site = &site("site.983b1d3d20c0.1", "translation_global_resource", GLOBAL);
const BUFFER_RESOURCE: &Site = &site("site.6c28fe154ec4.1", "translation_buffer_resource", BUFFER);
const BUFFER_LDS: &Site = &site(
    "site.d4229ad0f742.1",
    "translation_buffer_lds_tfe_unsupported",
    BUFFER,
);
const IMAGE_RESOURCE: &Site = &site("site.f8d3faf7c435.1", "translation_image_resource", IMAGE);
const IMAGE_PACKED: &Site = &site("site.02cec22ba216.1", "image_a16_d16_unsupported", IMAGE);
const SCALAR_RESOURCE: &Site = &site(
    "site.670a2111c6e2.1",
    "translation_scalar_buffer_resource",
    SCALAR,
);
const FORMAT_FLAGS: &Site = &site("site.d554ee53d352.1", fmtplan::refusal::LDS_TFE, BUFFER);
const FORMAT_D16: &Site = &site("site.8ed4ffe3f79b.1", fmtplan::refusal::D16, BUFFER);

const EMPTY: &Site = &site(
    "site.28840bfa027b.1",
    "translation_empty_program",
    "Saved AGC shader extent; AMD RDNA2 ISA §11.1",
);
const ADDRESSES: &Site = &site(
    "site.934480649bdc.1",
    "translation_gpu_resolved_addresses",
    "Vulkan PhysicalStorageBufferAddresses; translator Spec::addresses",
);
const RESOLVED: &Site = &site(
    "site.552e444f6206.1",
    "translation_gpu_resolved_resource",
    "AMD RDNA2 ISA §8.1 buffer descriptors; translator Plan::resources and Spec::gpu_res",
);
const PIXEL_ORDER: &Site = &site("site.dd1d8de148e6.1", pops::WAIT_SEQUENCE, POPS);
const PIXEL_MEMORY: &Site = &site(
    "site.1433541d80c2.1",
    pops::MEMORY_UNOFFERED,
    "Vulkan VK_KHR_vulkan_memory_model, inter-invocation visibility and availability",
);
const RING_BATCHED: &Site = &site(
    "site.634f1f72f5be.1",
    "translation_ring_batched",
    "Vulkan push constants; translator refusal ring command identity",
);
const FIXED_BATCHED: &Site = &site(
    "site.23647b584865.1",
    "layout_fixed_unsupported:batched",
    "Vulkan push constants; translator Spec::bindless and Spec::batched",
);
const WRAP: &Site = &site(
    "site.546915d43042.1",
    super::super::CYL_WRAP_UNOFFERED,
    "Mesa gfx103 SPI_PS_INPUT_CNTL.CYL_WRAP; Vulkan VK_KHR_fragment_shader_barycentric",
);
const DYNAMIC_TEXEL: &Site = &site(
    "site.97a4e4c01101.1",
    fmtplan::refusal::TEXEL_OFFSET_NOT_ELEMENT,
    "AMD RDNA2 ISA §8.1 buffer offsets; Vulkan Storage Texel Buffer coordinates",
);
const ATTR_LIMIT: &Site = &site(
    "site.25ffe33735fe.1",
    fmtplan::refusal::VERTEX_INPUT_OVER_LIMIT,
    "Vulkan VkPhysicalDeviceLimits::maxVertexInputAttributes; RDNA2 ISA buffer fetch",
);

/// Reuse the base preflight's exact checks, with site IDs that tie them to
/// the specific branch and its prerequisites in the translator catalogue.
pub fn instruction(guard: Guard) -> Option<Visit> {
    let site = match guard.name {
        "translation_flat_scratch_unsupported" => FLAT_FORM,
        "translation_global_lds_unsupported" => GLOBAL_LDS,
        "translation_global_resource" => GLOBAL_RESOURCE,
        "translation_buffer_resource" => BUFFER_RESOURCE,
        "translation_buffer_lds_tfe_unsupported" => BUFFER_LDS,
        "translation_image_resource" => IMAGE_RESOURCE,
        "image_a16_d16_unsupported" => IMAGE_PACKED,
        "translation_scalar_buffer_resource" => SCALAR_RESOURCE,
        _ => return None,
    };
    let verdict = guard.pass.map_or(
        Verdict::Residual("instruction_resource_plan_unproved"),
        Verdict::Exact,
    );
    Some(Visit {
        site,
        operand: guard.operand.map(u64::from),
        verdict,
    })
}

pub fn program_input(guard: Guard) -> Option<Visit> {
    let site = match guard.name {
        "translation_empty_program" => EMPTY,
        "translation_gpu_resolved_addresses" => ADDRESSES,
        "translation_gpu_resolved_resource" => RESOLVED,
        pops::WAIT_SEQUENCE => PIXEL_ORDER,
        pops::MEMORY_UNOFFERED => PIXEL_MEMORY,
        "translation_ring_batched" => RING_BATCHED,
        "layout_fixed_unsupported:batched" => FIXED_BATCHED,
        super::super::CYL_WRAP_UNOFFERED => WRAP,
        fmtplan::refusal::TEXEL_OFFSET_NOT_ELEMENT => DYNAMIC_TEXEL,
        fmtplan::refusal::VERTEX_INPUT_OVER_LIMIT => ATTR_LIMIT,
        _ => return None,
    };
    let verdict = guard.pass.map_or(
        Verdict::Residual("translator_inputs_unproved"),
        Verdict::Exact,
    );
    Some(Visit {
        site,
        operand: guard.operand.map(u64::from),
        verdict,
    })
}

/// Visits independent formatted access checks for each instruction, including
/// instructions after the first error from the planner.
pub fn formatted_accesses(code: &[Inst], plan: Option<&Plan>, mut visit: impl FnMut(Visit)) {
    if plan.is_some_and(|plan| {
        !plan
            .resources
            .iter()
            .any(|res| res.kind == ResKind::Buffer && res.formatted)
    }) {
        return;
    }
    for inst in code {
        let Some(access) = export_class::encoded_fetch(inst) else {
            continue;
        };
        for (site, pass) in [
            (FORMAT_FLAGS, !fmtplan::formatted_flags_bad(&access)),
            (FORMAT_D16, !fmtplan::formatted_d16_bad(&access)),
        ] {
            let verdict = if plan.is_some() {
                Verdict::Exact(pass)
            } else {
                Verdict::Assumed {
                    pass,
                    proof: "formatted_buffer_resource_plan_applies",
                }
            };
            visit(Visit {
                site,
                operand: Some(u64::from(access.pc)),
                verdict,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::translate::{preflight, tests::cs_spec, translate};

    fn decode(input: &[u32]) -> Vec<Inst> {
        let mut words = input.to_vec();
        words.push(0xbf81_0000);
        crate::decode_native_program(&words).unwrap()
    }

    #[test]
    fn formatted_access_siblings_match_the_native_plan_with_and_without_proof() {
        let clear = 0xe000_0000; // RDNA2 ISA §12.14 BUFFER_LOAD_FORMAT_X.
        let d16 = clear | 0x80 << 18; // BUFFER_LOAD_FORMAT_D16_X.
        for opcode in [clear, d16] {
            for flags in 0..4 {
                let code = decode(&[opcode | (flags & 1) << 16, 128 << 24 | (flags >> 1) << 23]);
                let plan = crate::analysis::analyze(&code, 4, 0);
                assert!(plan.resources.iter().any(|res| res.formatted));
                let result = fmtplan::format_plan(&code, &plan, false);
                let expected = if flags != 0 {
                    Some(fmtplan::refusal::LDS_TFE)
                } else if opcode == d16 {
                    Some(fmtplan::refusal::D16)
                } else {
                    None
                };
                assert_eq!(result.err(), expected);
                let mut exact = Vec::new();
                let mut proof = Vec::new();
                formatted_accesses(&code, Some(&plan), |row| exact.push(row));
                formatted_accesses(&code, None, |row| proof.push(row));
                assert_eq!(exact.len(), 2);
                assert_eq!(proof.len(), 2);
                for ((exact, proof), expected) in
                    exact.iter().zip(proof).zip([flags == 0, opcode == clear])
                {
                    assert_eq!(exact.site, proof.site);
                    assert_eq!(exact.operand, proof.operand);
                    assert_eq!(exact.verdict, Verdict::Exact(expected));
                    assert_eq!(
                        proof.verdict,
                        Verdict::Assumed {
                            pass: expected,
                            proof: "formatted_buffer_resource_plan_applies"
                        }
                    );
                }
                formatted_accesses(&code, Some(&Plan::default()), |_| {
                    panic!("no formatted resource")
                });
            }
        }
    }

    #[test]
    fn translator_first_error_and_later_resource_guard_share_native_operands() {
        let words = [0xe030_0000, 128 << 24, 0xdc00_a000, 0];
        let code = decode(&words);
        let none = Plan::default();
        let spec = cs_spec([1, 1, 1]);
        let mut rows = Vec::new();
        for inst in &code {
            preflight::instruction(inst, Some(&none), |guard| rows.extend(instruction(guard)));
        }
        assert!(rows.contains(&Visit::exact(BUFFER_RESOURCE, 0, Some(false), "-")));
        assert!(rows.contains(&Visit::exact(GLOBAL_LDS, 8, Some(false), "-")));
        assert!(
            translate(&code, &none, &spec)
                .err()
                .unwrap()
                .contains("buffer op without resource")
        );
        let filtered = translate(&code[1..], &none, &spec).unwrap();
        assert!(
            filtered
                .warnings
                .iter()
                .any(|warning| warning.contains("with the LDS bit"))
        );
        let mut blocked = Vec::new();
        preflight::instruction(&code[0], None, |guard| blocked.extend(instruction(guard)));
        assert_eq!(blocked[0].site, BUFFER_RESOURCE);
        assert_eq!(
            blocked[0].verdict,
            Verdict::Residual("instruction_resource_plan_unproved")
        );

        let code = decode(&words[..2]);
        let plan = crate::analysis::analyze(&code, 4, 0);
        assert!(plan.inst_res.contains_key(&0));
        let mut spec = spec;
        spec.user_sgprs = 4;
        preflight::instruction(&code[0], Some(&plan), |guard| {
            if let Some(row) = instruction(guard)
                && row.site == BUFFER_RESOURCE
            {
                assert_eq!(row.verdict, Verdict::Exact(true));
            }
        });
        assert!(translate(&code, &plan, &spec).is_ok());
    }

    #[test]
    fn translator_input_guards_preserve_native_first_error_order() {
        let code = decode(&[]);
        let plan = Plan::default();
        let spec = cs_spec([1, 1, 1]);
        let result = |code: &[Inst], plan: &Plan, spec: &crate::translate::Spec, site: &Site| {
            let mut outcomes = Vec::new();
            preflight::program(code, Some(plan), Some(spec), false, |guard| {
                if let Some(row) = program_input(guard)
                    && row.site == site
                {
                    outcomes.push(row.verdict);
                }
            });
            assert_eq!(outcomes.len(), 1, "{site:?}");
            outcomes[0]
        };
        assert_eq!(result(&[], &plan, &spec, EMPTY), Verdict::Exact(false));
        assert_eq!(result(&code, &plan, &spec, EMPTY), Verdict::Exact(true));
        assert_eq!(
            translate(&[], &plan, &spec).err().as_deref(),
            Some("empty program")
        );
        assert!(translate(&code, &plan, &spec).is_ok());
        let mut unaddressed = spec.clone();
        unaddressed.gpu_loads = 1;
        assert_eq!(
            result(&code, &plan, &unaddressed, ADDRESSES),
            Verdict::Exact(false)
        );
        assert!(
            translate(&code, &plan, &unaddressed)
                .err()
                .unwrap()
                .contains("GPU-resolved chains need device addresses")
        );
        assert_eq!(result(&code, &plan, &spec, ADDRESSES), Verdict::Exact(true));
    }
}
