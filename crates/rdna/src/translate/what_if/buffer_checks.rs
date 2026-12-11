use super::{Projection, Site, Verdict, Visit};
use crate::{
    Enc, Inst,
    analysis::Plan,
    translate::{FORMAT_NATIVE, FORMAT_RT, ResSpec, Spec, export_class, mem, preflight},
};

const FORMAT: &str =
    "AMD RDNA2 ISA Table 37 and §13.6.1, V# and MTBUF FORMAT; Mesa gfx10-rsrc GFX10_FORMAT";
const LOAD: &Site = &Site {
    id: "site.c45bc34d94d4.1",
    refusal: "storage_buffer_load_format_unsupported",
    source: FORMAT,
    stand_in: "V",
};
const STORE: &Site = &Site {
    id: "site.3ac3dcb66414.1",
    refusal: "storage_buffer_store_format_unsupported",
    source: FORMAT,
    stand_in: "V",
};

fn accepts(fmt: u16, store: bool) -> bool {
    mem::storage_buffer_format(fmt).is_some() || (!store && !mem::warn_invalid_load_format(fmt))
}

/// The existing storage-buffer formatted access before any SPIR-V writes.
/// Native texel/attribute forms have separate checks in the format planner.
pub fn buffer_formats(
    code: &[Inst],
    plan: &Plan,
    spec: Option<&Spec>,
    mut visit: impl FnMut(Visit),
) {
    for ins in code {
        let Some(access) = export_class::encoded_fetch(ins) else {
            continue;
        };
        if access.d16 {
            continue;
        }
        let site = if access.store { STORE } else { LOAD };
        let operand = Some(u64::from(ins.pc));
        let resource = preflight::resource(plan, ins).map(|(index, _)| index);
        let plan_spec = resource.zip(spec);
        let known_format = plan_spec.map(|(index, spec)| match spec.resources.get(index) {
            Some(ResSpec::Buffer { format, .. }) => *format,
            // This fallback is part of the existing storage-buffer
            // specialization, provided the concrete plan and spec exist.
            _ => 0,
        });
        if known_format == Some(FORMAT_NATIVE) {
            continue;
        }
        let format = if ins.enc == Enc::Mtbuf {
            Some(ins.mtbuf_format() as u16)
        } else {
            known_format.map(u16::from)
        };
        if let Some(format) = format {
            if format != u16::from(FORMAT_RT) {
                let pass = accepts(format, access.store);
                let verdict = if plan_spec.is_some() {
                    Verdict::Exact(pass)
                } else {
                    Verdict::Assumed {
                        pass,
                        proof: "formatted_buffer_uses_storage_buffer_view",
                    }
                };
                visit(Visit {
                    site,
                    operand,
                    verdict,
                });
            }
        } else {
            // The high bit selects the half; each low-six-bit mask is exact
            // for that half under the storage-buffer form's applicability.
            for (base, fields) in [
                (0u16, "V#.FORMAT[6]=0, index=V#.FORMAT[5:0]"),
                (64u16, "V#.FORMAT[6]=1, index=V#.FORMAT[5:0]"),
            ] {
                let mut projection = Projection {
                    fields,
                    encodings: 64,
                    applicable_bits: 0,
                    pass_bits: 0,
                };
                for index in 0..64 {
                    projection.observe(index, Some(accepts(base + u16::from(index), access.store)));
                }
                visit(Visit {
                    site,
                    operand,
                    verdict: Verdict::Projected(projection),
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::translate::{tests::cs_spec, translate};

    #[test]
    fn buffer_format_domains_agree_with_raw_storage_load_and_store() {
        for (store, opcode) in [(false, 0), (true, 4)] {
            let words = [0xe000_0000 | opcode << 18, 128 << 24, 0xbf81_0000];
            let code = crate::decode_native_program(&words).unwrap();
            let plan = crate::analysis::analyze(&code, 4, 0);
            let mut spec = cs_spec([1, 1, 1]);
            spec.user_sgprs = 4;
            let mut domains = Vec::new();
            buffer_formats(&code, &plan, None, |row| domains.push(row));
            assert_eq!(domains.len(), 2);
            for format in 0..128 {
                spec.resources = vec![ResSpec::Buffer {
                    format,
                    dst_sel: 0xFAC,
                }];
                let mut real = Vec::new();
                buffer_formats(&code, &plan, Some(&spec), |row| real.push(row));
                let Verdict::Projected(domain) = domains[(format / 64) as usize].verdict else {
                    unreachable!()
                };
                let pass = domain.pass_bits >> (format % 64) & 1 != 0;
                assert_eq!(real[0].verdict, Verdict::Exact(pass));
                let native = translate(&code, &plan, &spec).unwrap();
                let warning = if store {
                    format!("formatted store of format {format} unsupported")
                } else {
                    format!("buffer format {format} unsupported")
                };
                assert_eq!(
                    native.warnings.iter().any(|w| w == &warning),
                    !pass,
                    "{format}"
                );
            }
        }
    }
}
