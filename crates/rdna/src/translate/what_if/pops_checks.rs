//! Replay visits at the native POPS, analysis and export decisions.

use super::{NativePredicate, Site, Verdict, Visit};
use crate::{
    Inst,
    analysis::{Plan, Seeds},
    translate::{Output, R, SgFrame, Spec},
};

pub(crate) const fn site(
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

const SPIRV_INTERLOCK: &str = "Vulkan Fragment Operations, Interlocked Operations; SPV_EXT_fragment_shader_interlock, validation rules";
const SMEM: &str =
    "AMD RDNA2 ISA §§7.2.1 and 13.2, SMEM SBASE, SOFFSET and OFFSET; native pointer provenance";
const DESCRIPTOR: &str =
    "AMD RDNA2 ISA §§8.1, 9.1 and 13.7, descriptor inputs; native descriptor provenance";

pub(crate) const INTERLOCK_ORDER: &Site = &site(
    "site.d7e03b75254e.1",
    "pops_wait_sequence_unmatched",
    SPIRV_INTERLOCK,
    "P",
);
pub(crate) const INTERLOCK_COMPLETE: &Site = &site(
    "site.e46db2e10179.1",
    "pops_wait_sequence_unmatched",
    SPIRV_INTERLOCK,
    "P",
);
pub(crate) const FETCH_FLOW: &Site = &site(
    "site.aeac9a67430f.1",
    "fetch_bits_flow_unfollowed",
    "AMD RDNA2 ISA §§12.4–12.5 and 13.1, direct and indirect scalar control flow",
    "P",
);
pub(crate) const DESCRIPTOR_DWORDS: &Site = &site(
    "site.d4dd13900d5c.1",
    "plan_descriptor_dwords_unresolvable",
    DESCRIPTOR,
    "P",
);
pub(crate) const IMAGE_ORIGIN: &Site = &site(
    "site.9c65531c8d76.1",
    "plan_image_table_origin_overflows",
    SMEM,
    "P",
);
pub(crate) const SCALAR_ADDRESS: &Site = &site(
    "site.2f1b0ac324d6.1",
    "plan_s_load_address_unresolvable",
    SMEM,
    "P",
);
pub(crate) const POSITION_MISSING: &Site = &site(
    "site.fccd5fc08883.1",
    "export_pos_missing",
    "AMD RDNA2 ISA Table 106, EXP TARGET, COMPR and EN; Mesa gfx103 PA_CL_VS_OUT_CNTL",
    "P",
);
pub const LOD_OFFSET: &Site = &site(
    "site.f43a5afb3b55.1",
    "lod_image_table_load_not_translated",
    "AMD RDNA2 ISA §§7.2.1 and 13.7, table load and MIMG resource selector; native table allocation",
    "P",
);

const VALID_USE_DOMAIN: &str = "no_special_protocol:only_ordinary_instructions|matched_protocol:ordinary_instructions_or_unique_release; reads_and_packer_are_in_removed_poll_and_no_external_edge_enters_it";
const START_PHASE_DOMAIN: &str = "body_has_only_removed_poll_entry_edge; before_body_release_is_excluded_and_entry_phase_is_zero";
const COMPLETED_DOMAIN: &str = "entry_exists; all_reachable_nonterminal_paths_have_forward_successors_in_finite_program; each_reachable_terminal_is_after_release";
pub const LOD_TABLE_WRITES: &Site = &site(
    "site.73ffe8423270.1",
    "image_table_storage_unsupported",
    "AMD RDNA2 ISA §§7.1 and 8.2.6; native translator image table admission",
    "V",
);

pub(crate) fn pops_predicate(site: &Site, pass: bool) -> Option<NativePredicate> {
    const REACHED: &str = "decoded_program_and_prior_native_pops_checks";
    let structure = match site.id {
        "site.6be303bbd1c4.1" => {
            return Some(NativePredicate::all_structure(
                pass,
                REACHED,
                VALID_USE_DOMAIN,
            ));
        }
        "site.785eb2f9315a.3" => {
            return Some(NativePredicate::all_structure(
                pass,
                REACHED,
                START_PHASE_DOMAIN,
            ));
        }
        "site.785eb2f9315a.10" => {
            return Some(NativePredicate::all_structure(
                pass,
                REACHED,
                COMPLETED_DOMAIN,
            ));
        }
        "site.52485a408e39.1" => "live_collision_and_poll_scratch_disjoint_from_read_registers",
        "site.e1196cd6ae2c.1" => "known_successors_or_no_live_inputs_and_no_ordered_region",
        "site.785eb2f9315a.5" => "release_phase_open_and_combined_end_or_drained_counters",
        "site.785eb2f9315a.6" => "interlocked_instruction_has_no_cross_lane_read",
        _ => return None,
    };
    Some(NativePredicate::structure(pass, REACHED, structure))
}

/// The disabled instantiation uses a zero-sized callback. No state or dynamic
/// dispatch is carried in shader translation or provenance analysis.
pub(crate) struct Observer<const REPLAY: bool, F>(pub(crate) F);

impl<const REPLAY: bool, F: FnMut(Visit)> Observer<REPLAY, F> {
    #[inline]
    pub(crate) fn check(&mut self, site: &'static Site, operand: u64, pass: bool) {
        if REPLAY {
            let native = if site == FETCH_FLOW {
                NativePredicate::with_proof(
                    pass,
                    "the_program_is_queried_for_bits_used_from_an_image_fetch",
                )
            } else {
                NativePredicate::evaluated(pass)
            };
            (self.0)(Visit {
                site,
                operand: Some(operand),
                verdict: Verdict::Native(native),
            });
        }
    }
    #[inline]
    pub(crate) fn decided(&mut self, site: &'static Site, operand: u64, pass: bool) {
        if REPLAY {
            (self.0)(Visit {
                site,
                operand: Some(operand),
                verdict: Verdict::Native(NativePredicate::decided(site, pass)),
            });
        }
    }

    pub(crate) fn lod_offset_allocated(&mut self, operand: u64) {
        if REPLAY {
            let check = NativePredicate::all_structure(
                true,
                "native_lowering_reached_lod_feedback_for_an_admitted_image_table",
                "table_offsets_keys_equal_distinct_image_tables_load_pcs; all_allocated_before_instruction_emission_and_never_removed",
            ).at_branch(LOD_OFFSET);
            (self.0)(Visit { site: LOD_OFFSET, operand: Some(operand), verdict: Verdict::Native(check) });
        }
    }
}

/// Run the native plan analysis, including its early refusals, with replay visits.
/// Fetch-flow is common to every fetched resource, so evaluate it once per plan.
pub fn analyze(
    code: &[Inst],
    user_sgprs: u16,
    user_base: u16,
    seeds: &Seeds,
    visit: impl FnMut(Visit),
) -> Plan {
    let mut observer = Observer::<true, _>(visit);
    crate::analysis::observe_native(code, user_sgprs, user_base, seeds, &mut observer)
}

/// Observe the same instructions, allocated IDs and emitted module as the
/// native stage translation. The caller supplies the established device modes.
pub fn translate(
    code: &[Inst],
    plan: &Plan,
    spec: &Spec,
    frame: SgFrame,
    subgroup_lanes: u32,
    pops_memory_model: bool,
    visit: impl FnMut(Visit),
) -> R<Output> {
    let visit = std::cell::RefCell::new(visit);
    super::super::translate_with_checks(
        code,
        plan,
        spec,
        frame,
        subgroup_lanes,
        true,
        pops_memory_model,
        super::emit_checks::ReportLowering(|row| visit.borrow_mut()(row)),
        &mut Observer::<true, _>(|row| visit.borrow_mut()(row)),
    )
}

#[cfg(test)]
#[derive(Default)]
pub(crate) struct DecisionAudit(std::collections::BTreeMap<&'static str, (bool, bool)>);

#[cfg(test)]
impl DecisionAudit {
    pub(crate) fn visit(&mut self, row: Visit) {
        if let Verdict::Native(result) = row.verdict
            && result.branch_id() == Some(row.site.id)
        {
            let (pass, fail) = self.0.entry(row.site.id).or_default();
            if result.passed() {
                *pass = true;
            } else {
                *fail = true;
            }
        }
    }

    pub(crate) fn require_both(&self, sites: &[&Site]) {
        for site in sites {
            assert_eq!(self.0.get(site.id), Some(&(true, true)), "{}", site.id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        analysis,
        tables::{self, Table},
    };

    const END: u32 = 0xbf81_0000;

    fn opcode(table: Table, name: &str) -> u32 {
        u32::from(
            table
                .iter()
                .find(|(_, entry)| entry.split('/').next() == Some(name))
                .unwrap()
                .0,
        )
    }

    fn sop2(name: &str, dest: u32, src0: u32, src1: u32) -> u32 {
        0x8000_0000 | opcode(tables::SOP2, name) << 23 | dest << 16 | src1 << 8 | src0
    }

    fn smem(op: u32, dest: u32, base: u32, soffset: u16, imm: i32) -> [u32; 2] {
        // AMD RDNA2 ISA Table 73: OP[25:18], SDATA[12:6], SBASE[5:0].
        // DWORD1: SOFFSET[31:25] and signed OFFSET[20:0].
        [
            0xf400_0000 | op << 18 | dest << 6 | base / 2,
            u32::from(soffset) << 25 | (imm as u32 & 0x1f_ffff),
        ]
    }

    fn plan(words: &[u32], users: u16) -> (Plan, Vec<Visit>) {
        let code = crate::decode_native_program(words).unwrap();
        let mut rows = Vec::new();
        let observed = analyze(&code, users, 0, &Seeds::default(), |row| rows.push(row));
        let native = analysis::analyze_native(&code, users, 0, &Seeds::default());
        assert_eq!(format!("{observed:?}"), format!("{native:?}"), "{words:x?}");
        (observed, rows)
    }

    fn outcome(row: &Visit) -> bool {
        let Verdict::Native(native) = row.verdict else {
            panic!("{row:?}")
        };
        native.passed()
    }

    #[test]
    fn decision_audit_ignores_projected_outcomes_and_other_branch_ids() {
        let mut audit = DecisionAudit::default();
        for verdict in [
            Verdict::Native(NativePredicate::evaluated(true)),
            Verdict::Native(NativePredicate::decided(LOD_TABLE_WRITES, false)),
            Verdict::Projected(super::super::Projection {
                fields: "offset membership", encodings: 2, applicable_bits: 3, pass_bits: 1,
            }),
        ] {
            audit.visit(Visit { site: LOD_OFFSET, operand: None, verdict });
        }
        assert!(audit.0.is_empty());
    }

    #[test]
    fn fetch_flow_visits_all_control_flow_classes() {
        let check = |words: &[u32], pass: bool| {
            let code = crate::decode_native_program(words).unwrap();
            let native = analysis::fetched_bits(&code, 0, 0, &Default::default(), 0);
            assert_eq!(native.is_ok(), pass, "{words:x?}");
            let mut seen = Vec::new();
            let observed =
                analysis::fetched_flow(&code, &mut Observer::<true, _>(|row| seen.push(row)));
            assert_eq!(observed, native.map(|_| ()));
            assert_eq!(seen.iter().all(outcome), pass, "{words:x?} {seen:?}");
            assert!(!seen.is_empty(), "{words:x?}");
        };

        // SOPP's signed SIMM16 addresses instruction boundaries relative to
        // the next word. The four classes are in-extent forward/backward,
        // an extension word, and an address outside the decoded extent.
        let literal = [0xbe80_03ff, 128];
        for &(op, name) in tables::SOPP {
            if !(name == "s_branch" || name.starts_with("s_cbranch_")) {
                continue;
            }
            let branch = 0xbf80_0000 | u32::from(op) << 16;
            check(&[branch, END], true);
            check(&[literal[0], literal[1], branch | 0xfffd, END], true);
            check(&[branch, literal[0], literal[1], END], true);
            check(&[branch | 1, literal[0], literal[1], END], false);
            for imm in [3, 0x7fff, 0x8000, 0xfffe] {
                check(&[branch | imm, END], false);
            }
        }
        // Indirect targets change no outcome when the source pair changes.
        for name in ["s_setpc_b64", "s_swappc_b64", "s_rfe_b64"] {
            for src in (0..106).step_by(2) {
                let word = 0xbe80_0000 | opcode(tables::SOP1, name) << 8 | src;
                check(&[word, END], false);
            }
        }
        let call = 0xb000_0000 | opcode(tables::SOPK, "s_call_b64") << 23;
        for imm in [0, 1, 0x7fff, 0x8000, 0xffff] {
            check(&[call | imm, END], false);
        }
        check(&[END], true);
    }

    #[test]
    fn native_analysis_visits_scalar_widths_and_base_provenance() {
        // The address guard reads only the provenance of the SBASE pair.
        // SOFFSET=SGPR can be known or dynamic; NULL is the immediate form.
        let move_soffset = 0xbea8_0381; // s_mov_b32 s40, 1
        for width in 0..5 {
            for base in (0..128).step_by(2) {
                for soffset in [crate::OP_NULL, 40, 42] {
                    let [lo, hi] = smem(width, 64, base, soffset, 4);
                    let (plan, rows) = plan(&[move_soffset, lo, hi, END], 32);
                    let check = rows.iter().find(|row| row.site == SCALAR_ADDRESS).unwrap();
                    assert_eq!(outcome(check), base < 32, "{base} {width} {soffset}");
                    assert_eq!(
                        plan.errors
                            .iter()
                            .any(|e| e.contains("s_load with unresolvable address")),
                        base >= 32
                    );
                }
            }
        }

        let [ptr_lo, ptr_hi] = smem(1, 4, 0, crate::OP_NULL, 0);
        let [load_lo, load_hi] = smem(0, 8, 4, crate::OP_NULL, 0);
        let (plan, rows) = plan(&[ptr_lo, ptr_hi, load_lo, load_hi, END], 2);
        assert!(plan.errors.is_empty());
        assert_eq!(
            rows.iter()
                .filter(|r| r.site == SCALAR_ADDRESS && outcome(r))
                .count(),
            2
        );
        assert_eq!(plan.loads.len(), 2);
    }

    #[test]
    fn native_analysis_visits_image_table_origin_at_the_unsigned_boundary() {
        let low = sop2("s_add_u32", 4, 0, 255);
        let high = sop2("s_addc_u32", 5, 1, 128);
        // The table case requires DWORDX8, a known base and dynamic SOFFSET.
        // OFFSET is signed: negative and zero collapse to zero native bias.
        // Positive values round down to a dword. Check both sides of overflow
        // and both extremes of the signed 21-bit OFFSET.
        for offset in [-0x100000, -4, -1, 0, 1, 3, 4, 7, 8, 0xfffff] {
            for bias in [0, u32::MAX - 8, u32::MAX - 7, u32::MAX - 3, u32::MAX] {
                let [lo, hi] = smem(3, 8, 4, 2, offset);
                let (plan, rows) = plan(&[low, bias, high, lo, hi, END], 3);
                let check = rows.iter().find(|r| r.site == IMAGE_ORIGIN).unwrap();
                let passes =
                    u64::from(bias) + i64::from((offset & !3).max(0)) as u64 <= u64::from(u32::MAX);
                assert_eq!(outcome(check), passes, "{bias:#x} {offset}");
                assert_eq!(
                    plan.errors
                        .iter()
                        .any(|e| e.contains("image table origin overflows")),
                    !passes
                );
            }
        }
        // Other widths, literal/constant offsets and null offsets are not
        // image-table origins. Keep the translated scalar-load path.
        for op in 0..5 {
            for soffset in [crate::OP_NULL, 2] {
                if op == 3 && soffset == 2 {
                    continue;
                }
                let [lo, hi] = smem(op, 8, 0, soffset, 0);
                assert!(
                    plan(&[lo, hi, END], 3)
                        .1
                        .iter()
                        .all(|row| row.site != IMAGE_ORIGIN)
                );
            }
        }
    }

    #[test]
    fn native_analysis_visits_resolved_and_unresolved_resource_dwords() {
        use analysis::{Prov, ResKind};
        let mimg = [0xf000_0108, 4 << 8];
        let mubuf = [0xe050_2000, 0x8000_0100];
        // User, Unknown and unresolved partial Table are distinct provenance
        // classes. A whole Table is converted to the proven descriptor of its
        // table resource. A single Unknown anywhere in the descriptor fails.
        for (words, kind, width) in [(mubuf, ResKind::Buffer, 4), (mimg, ResKind::Image, 8)] {
            for users in 0..=width {
                let (plan, rows) = plan(&[words[0], words[1], END], users);
                assert_eq!(plan.resources[0].kind, kind);
                assert_eq!(
                    outcome(
                        rows.iter()
                            .find(|row| row.site == DESCRIPTOR_DWORDS)
                            .unwrap()
                    ),
                    users == width
                );
            }
        }

        let [lo, hi] = smem(3, 8, 0, 2, 0);
        let image_s8 = mimg[1] | 2 << 16;
        let (table, rows) = plan(&[lo, hi, mimg[0], image_s8, END], 3);
        assert!(
            table
                .resources
                .iter()
                .any(|r| r.kind == ResKind::ImageTable)
        );
        assert!(
            rows.iter()
                .filter(|row| row.site == DESCRIPTOR_DWORDS)
                .all(outcome)
        );

        let [lo, hi] = smem(2, 8, 0, 2, 0);
        let [buffer_lo, buffer_hi] = smem(10, 8, 0, 2, 0);
        let (partial, rows) = plan(&[lo, hi, buffer_lo, buffer_hi, mimg[0], image_s8, END], 3);
        assert!(
            partial.resources.iter().any(|r| r.kind == ResKind::Image
                && r.dwords.iter().any(|p| matches!(p, Prov::Table(..))))
        );
        assert!(
            rows.iter()
                .any(|row| row.site == DESCRIPTOR_DWORDS && !outcome(row))
        );

        // A descriptor loaded from a proved pointer has Mem words. Const can
        // replace one of those words. Dynamic scalar loads make an explicit
        // Global descriptor with both PtrLo and PtrHi.
        let [lo, hi] = smem(3, 8, 0, crate::OP_NULL, 0);
        let const_s8 = 0xbe88_0380;
        let (resolved, rows) = plan(&[lo, hi, const_s8, mimg[0], image_s8, END], 2);
        assert!(matches!(resolved.resources[0].dwords[0], Prov::Const(0)));
        assert!(matches!(resolved.resources[0].dwords[1], Prov::Mem(..)));
        assert!(
            rows.iter()
                .filter(|row| row.site == DESCRIPTOR_DWORDS)
                .all(outcome)
        );
        assert!(matches!(
            table.resources[0].dwords.as_slice(),
            [Prov::PtrLo(..), Prov::PtrHi(..)]
        ));
    }
}
