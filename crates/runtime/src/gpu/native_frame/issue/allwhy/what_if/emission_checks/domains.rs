use crate::seal_audit::{Direction, DomainProof};
use rdna::seal::registry::{self, ExpectedOutcome, InputKind};
use rdna::translate::Spec;
use std::collections::BTreeSet;

const CLASSES: &[(&str, &str)] = &[("specialized", "premise")];

// RDNA2 ISA §6.2 and §13. The translator sees the normalized nine-bit
// selector after encoding-specific source selection. The POPS selector is
// governed by an earlier check and never reaches supported_operand.
fn scalar_class(selector: u16) -> Option<(&'static str, ExpectedOutcome<'static>)> {
    use ExpectedOutcome::{Fail, Pass};
    Some(match selector {
        0..=127 => ("scalar-register", Pass),
        128..=192 => ("unsigned-inline", Pass),
        193..=208 => ("signed-inline", Pass),
        209..=238 | 249..=250 | 254 => ("unsupported-selector", Fail),
        239 => return None,
        240..=248 => ("floating-inline", Pass),
        251..=252 => ("mask-zero", Pass),
        253 => ("scalar-condition", Pass),
        255 => ("literal", Pass),
        256..=511 => ("vector-register", Pass),
        _ => return None,
    })
}

// SOPP.OP is seven bits (RDNA2 ISA §13.1.5). Only decoded branch
// instructions reach the branch-form decision. SIMM16 selects the target
// but has no bearing on which form is selected once that target is legal.
fn sopp_class(op: u16) -> Option<(&'static str, ExpectedOutcome<'static>)> {
    let inst = rdna::decode(&[0xbf80_0001 | (u32::from(op) << 16)], 0).unwrap();
    inst.branch_target()?;
    let class = inst.name()?;
    let outcome = match op {
        2 | 4..=9 => ExpectedOutcome::Pass,
        _ => ExpectedOutcome::Fail,
    };
    Some((class, outcome))
}

fn flat_class(seg: u16) -> Option<(&'static str, ExpectedOutcome<'static>)> {
    // RDNA2 ISA §13.8.1 Table 102. The fourth field value is refused by
    // native decode before the translator chooses a defined segment.
    Some(match seg {
        0 => ("flat", ExpectedOutcome::Fail),
        1 => ("scratch", ExpectedOutcome::Fail),
        2 => ("global", ExpectedOutcome::Pass),
        _ => return None,
    })
}

fn wrap_class(spec: &Spec) -> &'static str {
    use rdna::translate::Stage;
    match (
        spec.stage,
        spec.ps_words.cyl_wrap.iter().any(|&mask| mask != 0),
        spec.barycentric,
    ) {
        (Stage::Fragment, true, false) => "wrapped-without-offer",
        (Stage::Fragment, true, true) => "wrapped-with-offer",
        (Stage::Fragment, false, _) => "pixel-without-wrap",
        _ => "non-pixel",
    }
}

pub(super) fn input_class(predicate: &str, operand: u64, spec: &Spec) -> &'static str {
    match predicate {
        "emit.supported_operand" => scalar_class(operand as u16).expect("decoded operand").0,
        "emit.sopp_branch" => sopp_class(operand as u16).expect("decoded SOPP branch").0,
        "emit.flat_segment" => flat_class(operand as u16).expect("decoded FLAT segment").0,
        "emit.cyl_wrap" => wrap_class(spec),
        "emit.pops_operand" => "retained-operands",
        // The P scenarios fix the particular prerequisite named by the
        // row. An open operand under that premise has every reachable
        // native return arm as an obligation, even within the same class.
        _ => "premise",
    }
}

pub(super) fn validate_registry(entries: &[registry::Entry<'_>]) {
    use ExpectedOutcome::{Fail, Pass};
    use rdna::translate::{TestsDeclare, emission_seal::domain};
    let mut predicates = BTreeSet::new();
    for binding in entries
        .iter()
        .filter(|entry| entry.binding.predicate.starts_with("emit."))
    {
        let predicate = binding.binding.predicate;
        if !predicates.insert(predicate) {
            continue;
        }
        let expected: BTreeSet<_> = match predicate {
            "emit.supported_operand" => (0..512).filter_map(scalar_class).collect(),
            "emit.sopp_branch" => (0..128).filter_map(sopp_class).collect(),
            "emit.flat_segment" => (0..4).filter_map(flat_class).collect(),
            "emit.cyl_wrap" => [
                ("wrapped-without-offer", Fail),
                ("wrapped-with-offer", Pass),
                ("pixel-without-wrap", Pass),
                ("non-pixel", Pass),
            ]
            .into_iter()
            .collect(),
            "emit.fixed_batched" => [false, true]
                .into_iter()
                .flat_map(|fixed| {
                    [false, true].map(|batch| {
                        (
                            domain::fixed_batch_class(fixed, batch),
                            if fixed && batch { Fail } else { Pass },
                        )
                    })
                })
                .collect(),
            "emit.early_depth" => [
                TestsDeclare::Nothing,
                TestsDeclare::EarlyFragmentTests,
                TestsDeclare::EarlyAndLateFragmentTests,
            ]
            .into_iter()
            .flat_map(|mode| {
                [false, true].map(|exports| {
                    (
                        domain::depth_declaration_class(mode, exports),
                        if exports && mode != TestsDeclare::Nothing {
                            Fail
                        } else {
                            Pass
                        },
                    )
                })
            })
            .collect(),
            "emit.pops_memory" => [false, true]
                .into_iter()
                .flat_map(|memory| {
                    [false, true].map(|offer| {
                        (
                            domain::pops_memory_class(memory, offer),
                            if memory && !offer { Fail } else { Pass },
                        )
                    })
                })
                .collect(),
            "emit.wave_mask_env" | "emit.subgroup_wave_env" | "emit.lockstep_env" => {
                [("option-present", Pass), ("option-absent", Fail)]
                    .into_iter()
                    .collect()
            }
            "emit.pops_operand" => [("retained-operands", Pass)].into_iter().collect(),
            _ if DOMAINS.iter().any(|(name, ..)| *name == predicate) => {
                [("premise", Pass)].into_iter().collect()
            }
            _ => {
                assert_eq!(
                    binding.kind,
                    InputKind::Premise,
                    "{predicate} requires an independent varied domain"
                );
                [("premise", Pass), ("premise", Fail)].into_iter().collect()
            }
        };
        let registered: BTreeSet<_> = entries
            .iter()
            .filter(|entry| entry.binding.predicate == predicate)
            .map(|entry| (entry.class, entry.binding.outcome))
            .collect();
        assert_eq!(expected, registered, "legal input classes for {predicate}");
    }
}

// Each premise names the production entry and the state it establishes. The
// exclusion is over that state, regardless of the value read or the shader PC.
const DOMAINS: &[(&str, &str, &str)] = &[
    (
        "emit.label_block",
        "A native emission helper requests its phi predecessor in an open block",
        "a_when and the guarded memory joins call current_label inside an opened block or after another successful helper returned in its merge block",
    ),
    (
        "emit.label_id",
        "current_label obtained a selected function and block",
        "the Builder opens every selected block with OpLabel and a result ID, and the native emitter never removes that label",
    ),
    (
        "emit.loop_block",
        "A native counted loop is inserted into an open predecessor",
        "The swizzled store marks and the table-probe loop are emitted from a shader instruction in an open block, with any inner helpers returning in an open merge",
    ),
    (
        "emit.loop_label",
        "counted_loop obtained a selected function and block",
        "Every selected predecessor comes from Builder::begin_block and retains its OpLabel result ID",
    ),
    (
        "emit.leader_read",
        "A lowered append result read is in Appends::results",
        "Only an admitted append inserts its result reads, after inserting a leader. The prologue declares the variable for any nonempty leaders set",
    ),
    (
        "emit.leader_write",
        "A lowered append reaches an EXEC write in Appends::leaders",
        "The prologue declares its leader variable for any nonempty leaders set. The set and variable survive until the shader body is emitted",
    ),
    (
        "emit.pops_structured",
        "emit_body reached a multi-block retained POPS region",
        "prepare proved all edges outside the removed poll go forward and excluded dispatcher mode. After removal there are no loop ranges and the dispatcher-for-loops switch is inapplicable",
    ),
    (
        "emit.pops_operand",
        "A source reaches the strict operand emitter after native POPS preparation",
        "prepare rejects exiting-wave source 239 outside a pixel shader and rejects any retained read outside its removed recognized poll. SMEM SOFFSET is seven bits and vector-only fields cannot encode this scalar source",
    ),
    (
        "emit.sampler_fixed",
        "A bindless sample names a sampler in the native resource plan",
        "MIMG analysis constructs the sampler index from a resource of kind Sampler. Translation inserts every resource of that kind before emitting an image instruction",
    ),
    (
        "emit.sampler_push",
        "A pushed sample names a sampler in the native resource plan",
        "MIMG analysis constructs the sampler index from a resource of kind Sampler. Translation inserts every resource of that kind before emitting an image instruction",
    ),
    (
        "emit.table_load_fixed",
        "A fixed-layout ImageTable resource reached its scalar-load lookup",
        "Analysis creates ImageTable only for the eight words of one recorded table load and stores Some(pc). Resource deduplication includes the load PC and does not erase it",
    ),
    (
        "emit.table_load_push",
        "A push-layout ImageTable resource reached its scalar-load lookup",
        "The same analysis constructs ImageTable with Some(pc) before either layout chooses its return arm",
    ),
    (
        "emit.sgpr_entry_offset",
        "A populated SGPR hoist is reinserted in its entry block",
        "The prologue offset instruction dominates all hoisted reads. Only the new suffix after a read's starting index is removed before reinsertion",
    ),
    (
        "emit.sgpr_entry_block",
        "A populated SGPR hoist is reinserted in its recorded function",
        "The recorded function was selected after opening its first block. Builder appends functions and blocks and the emitter does not delete the entry block",
    ),
    (
        "emit.sgpr_load_block",
        "A batched data read is emitted in the function owning its SGPR hoist",
        "The prologue and each translated instruction execute with a selected block. Helper functions cannot enter the hoisting case for a different function",
    ),
    (
        "emit.sgpr_hoist_table",
        "sgpr_data takes its new-read path in the function with a hoist",
        "Entry to that path requires an existing hoist. Building the load cannot remove it. The only take is placement after the completed function",
    ),
    (
        "emit.sgpr_uniform",
        "sgpr_data selected its batched uniform-buffer load",
        "The caller chooses sgpr_data_split only while sgpr_ub is present, and the binding is unchanged throughout the function",
    ),
    (
        "emit.sgpr_split_offset",
        "sgpr_data selected its batched uniform-buffer load after the prologue",
        "The same prologue sets sgpr_base before installing the hoist. All data reads in that path retain the base",
    ),
    (
        "emit.sgpr_hoist_function",
        "The batched compute prologue is installing its SGPR hoist",
        "Native translation began its entry function before the prologue emitted the command offset, and ends the function after emitting the body",
    ),
    (
        "emit.sgpr_index_offset",
        "A resource or data read requires the command-relative SGPR base",
        "Compute, vertex and pixel batching assign the base in their prologues. The remaining caller reaches this check only with sgpr_pc set, whose prologue loads the base before any indexed read",
    ),
    (
        "emit.append_ballot_uniform",
        "A candidate ballot passes the earlier native append shape checks",
        "The selected EXEC copy was already proved uniform. The ballot must share that block with one of those copies. Uniformity is per block and uses the same instruction-boundary partition",
    ),
    (
        "emit.image_sample_type",
        "A native image declaration reached its numerical-class emission loop",
        "The declaration expands Any to Float, Sint and Uint before calling image_sample_type. Each of the other variants is already concrete",
    ),
    (
        "emit.fixed_binding",
        "The ordinary fixed-layout emitter reached its final binding check",
        "The old bindings require a nonfixed layout, or buffer resources without addresses already stopped at fixed-input admission. The private table probe has a separate check",
    ),
    (
        "emit.texel_access",
        "The formatted access plan selected a native Texel form",
        "fmtplan::decide creates Texel only from a nonempty access list and inserts matching entries for that resource before the declaration iterates forms",
    ),
    (
        "emit.wave_any",
        "branch_cond chose a workgroup vote in compute lockstep without wave masks",
        "Lockstep is compute-only and without wave masks subgroup waves cannot be selected. The prologue declares both workgroup vote variables and the compute stage supplies LocalInvocationIndex",
    ),
    (
        "emit.wave_ballot",
        "lane_mask selected the workgroup ballot for a complete mask",
        "own_bit is only set in compute wave-mask lockstep. The alternate subgroup route is chosen if subgroup waves are enabled, otherwise the workgroup vote state was declared in the prologue",
    ),
];

const TRANSLATOR: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../rdna/src/translate/mod.rs"
));
const ANALYSIS: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../rdna/src/analysis.rs"
));
const MEMORY: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../rdna/src/translate/mem.rs"
));
const POPS: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../rdna/src/translate/pops.rs"
));
const POPS_DECISIONS: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../rdna/src/translate/pops/decisions.rs"
));
const FORMAT_PLAN: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../rdna/src/translate/fmtplan.rs"
));
const UNIFORM: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../rdna/src/uniform.rs"
));

pub(in crate::gpu::native_frame::issue::allwhy::what_if) fn ordered(
    source: &str,
    clauses: &[&str],
) -> bool {
    let mut rest = source;
    clauses.iter().all(|clause| {
        let Some((_, after)) = rest.split_once(clause) else {
            return false;
        };
        rest = after;
        true
    })
}

fn once(source: &str, expression: &str) -> bool {
    source.matches(expression).count() == 1
}

fn proved(predicate: &str) -> bool {
    // These are proof obligations on reaching states. A successful builder
    // visit cannot discharge them. Each order below is the constructor and
    // consumers of the invariant, and single-writer checks protect cached
    // state from an alternate population or invalidation path.
    let ordered_wait = ordered(
        POPS,
        &[
            "trace.check(STRAY_POP",
            "region.memory = prove_boundaries",
            "check_reads(code, raw, Some",
        ],
    );
    let structured = ordered(
        TRANSLATOR,
        &[
            "match emission.prepare_pops(code, spec)",
            "let lowered = pops_region.map(|r| r.body(code))",
            "let code = lowered.as_deref().unwrap_or(code)",
        ],
    ) && ordered(
        POPS_DECISIONS,
        &[
            "if !spec.force_dispatcher && spec.probe.is_none() && spec.dump.is_none()",
            "if next > at",
            "next != region.body || at == region.start",
        ],
    ) && POPS.contains("code[..self.start].iter().chain(&code[self.body..])")
        && TRANSLATOR.contains("if t <= ins.pc {");
    let entry = ordered(
        TRANSLATOR,
        &[
            "let func = e(tr.b.begin_function",
            "e(tr.b.begin_block(None))?",
            "tr.start_sgpr_hoist(base)?",
            "tr.place_sgpr_hoist()?",
        ],
    );
    let hoist = entry
        && once(TRANSLATOR, "self.sgpr_hoist = Some(")
        && once(TRANSLATOR, "self.sgpr_hoist.take()");
    let sgpr = ordered(
        TRANSLATOR,
        &["if self.sgpr_ub.is_some() { self.sgpr_data_split(idx)? }"],
    ) && once(TRANSLATOR, "tr.sgpr_ub = Some(");
    let leader = ordered(
        TRANSLATOR,
        &[
            "out.leaders.insert(e.pc)",
            "out.results.extend(results.iter()",
            "if !tr.sg.leaders.is_empty()",
            "tr.leader = Some(",
        ],
    ) && once(TRANSLATOR, "tr.leader =");
    let vote = ordered(
        TRANSLATOR,
        &[
            "if tr.lockstep {",
            "// (Subgroup waves vote nowhere: no workgroup memory.)",
            "if !tr.sg_waves {",
            "tr.vote_ctr = Some(",
            "tr.vote = Some(",
        ],
    ) && once(TRANSLATOR, "tr.vote_ctr =")
        && once(TRANSLATOR, "tr.vote =")
        && once(MEMORY, "tr.local_index = Some(");
    let sampler = ordered(
        ANALYSIS,
        &[
            "let samp = if name.starts_with(\"image_sample\")",
            "kind: ResKind::Sampler",
            "plan.inst_res.insert(ins.pc, (img, samp))",
        ],
    ) && once(TRANSLATOR, "sampler_res.insert(")
        && ordered(
            TRANSLATOR,
            &["(ResKind::Sampler, _) => {", "tr.sampler_res.insert(i)"],
        );
    match predicate {
        "emit.label_block" => ordered(
            MEMORY,
            &[
                "fn a_when(&mut self, c: Word",
                "self.current_label()?",
                "self.b.begin_block(Some(body))",
                "then(self)?",
                "self.current_label()?",
                "self.b.begin_block(Some(merge))",
            ],
        ),
        "emit.loop_block" => {
            TRANSLATOR.contains("let func = e(tr.b.begin_function")
                && ordered(
                    TRANSLATOR,
                    &[
                        "fn counted_loop(",
                        "emission_seal::loop_block(evaluation, &self.b)",
                        "self.b.begin_block(Some(head))",
                        "self.b.begin_block(Some(merge))",
                    ],
                )
                && MEMORY.contains(".counted_loop(")
        }
        "emit.label_id" | "emit.loop_label" => {
            // Builder::begin_block creates an OpLabel with Some(id) for
            // supplied and fresh IDs alike. Every selected block is added
            // by that operation. No emitter overwrites a Block label.
            !TRANSLATOR.contains(".label =")
                && !MEMORY.contains(".label =")
                && ["fn current_label(", "fn counted_loop("]
                    .into_iter()
                    .all(|site| {
                        TRANSLATOR.split_once(site).is_some_and(|(_, body)| {
                            body.lines().take(8).any(|line| {
                                line.contains(".label.as_ref().and_then(|l| l.result_id)")
                            })
                        })
                    })
        }
        "emit.leader_read" | "emit.leader_write" => leader,
        "emit.pops_structured" => structured && ordered_wait,
        "emit.pops_operand" => {
            // Every operand emitter takes an eight/nine-bit scalar selector
            // covered by reads_exit, a seven-bit SMEM source, or a VGPR
            // biased by 256. The latter two ranges exclude 239. For the
            // scalar cases prepare rejects nonfragment reads and removes
            // the only allowed poll before native emission.
            let exit = rdna::OP_POPS_EXITING_WAVE_ID;
            !(0..128).contains(&exit)
                && !(256..512).contains(&exit)
                && (0..512).all(|selector| scalar_class(selector).is_none() == (selector == exit))
                && ordered(
                    POPS,
                    &[
                        "fn reads_exit",
                        "i.ssrc0() == exit",
                        "i.ssrc1() == exit",
                        "i.buf_soffset() == exit",
                        "let slots = scalar_slots(i);",
                    ],
                )
                && ordered(
                    POPS,
                    &[
                        "let poll = reads_exit(i)",
                        "trace.varied(OUTSIDE_PIXEL",
                        "if !uses_special",
                    ],
                )
                && POPS_DECISIONS.contains("if !poll || stage == Stage::Fragment")
                && ordered_wait
                && structured
        }
        "emit.sampler_fixed" | "emit.sampler_push" => sampler,
        "emit.table_load_fixed" | "emit.table_load_push" => {
            once(ANALYSIS, "kind: ResKind::ImageTable")
                && ordered(
                    ANALYSIS,
                    &[
                        "x.kind == r.kind",
                        "x.table == r.table",
                        "self.resources.push(r)",
                        "Prov::Table(pc, 0)",
                        "plan.table_loads.get(&pc)",
                        "kind: ResKind::ImageTable",
                        "table: Some(pc)",
                    ],
                )
                && ordered(
                    TRANSLATOR,
                    &[
                        "(ResKind::ImageTable, Some(ResSpec::Image",
                        "emit::TABLE_LOAD_FIXED.native_result",
                        "emit::TABLE_LOAD_PUSH.native_result",
                    ],
                )
        }
        "emit.sgpr_load_block" => {
            hoist
                && ordered(
                    TRANSLATOR,
                    &[
                        "let Some(h) = self.sgpr_hoist.as_ref()",
                        "self.b.selected_function() != Some(h.func)",
                        "emit::SGPR_LOAD_BLOCK.native_result",
                    ],
                )
        }
        "emit.sgpr_hoist_table" => {
            hoist
                && ordered(
                    TRANSLATOR,
                    &[
                        "let Some(h) = self.sgpr_hoist.as_ref()",
                        "self.attach_hoisted_reads(idx, v, moved)?",
                        "emit::SGPR_HOIST_TABLE.native_result",
                    ],
                )
        }
        "emit.sgpr_hoist_function" => entry,
        "emit.sgpr_entry_block" | "emit.sgpr_entry_offset" => {
            hoist
                && ordered(
                    TRANSLATOR,
                    &[
                        "let before = self.b.module_ref().functions[f].blocks[bi].instructions.len()",
                        ".instructions.split_off(before)",
                        "self.sgpr_hoist = Some(SgprHoist { func, after: base",
                        "let Some(h) = self.sgpr_hoist.take()",
                        ".blocks.first_mut()",
                        "entry.instructions.iter().position(|i| i.result_id == Some(h.after))",
                    ],
                )
        }
        "emit.sgpr_uniform" => sgpr,
        "emit.sgpr_split_offset" => {
            sgpr && hoist
                && ordered(
                    TRANSLATOR,
                    &["tr.sgpr_base = Some(base)", "tr.start_sgpr_hoist(base)?"],
                )
        }
        "emit.sgpr_index_offset" => ordered(
            TRANSLATOR,
            &[
                "if self.spec.sgpr_pc.is_none() && !self.spec.batched",
                "emit::SGPR_INDEX_OFFSET.native_result",
                "tr.sgpr_base = Some(base)",
                "tr.sgpr_base = Some(own)",
                "tr.sgpr_base = Some(e(tr.b.load",
                "tr.sgpr_base = Some(e(tr.b.load",
                "tr.sgpr_base = Some(e(tr.b.load",
                "tr.place_sgpr_hoist()?",
            ],
        ),
        "emit.append_ballot_uniform" => {
            ordered(
                TRANSLATOR,
                &[
                    "APPEND_EXEC_COPY.native_continue",
                    "execs.push(ie)",
                    "APPEND_BALLOT_BLOCK.native_continue",
                    "APPEND_BALLOT_UNIFORM.native_continue",
                ],
            ) && UNIFORM.contains("pub fn is_uniform(&self, pc: u32)")
        }
        "emit.image_sample_type" => ordered(
            TRANSLATOR,
            &[
                "let classes: &[NumClass] = if any { &[NumClass::Float, NumClass::Sint, NumClass::Uint] }",
                "for &class in classes",
                "emit::image_sample_type(class",
            ],
        ),
        "emit.fixed_binding" => ordered(
            TRANSLATOR,
            &[
                "if spec.bindless {",
                "let refusal = emit::fixed_inputs",
                "return Err(format!(\"layout_fixed_unsupported:{why}",
                "if !spec.bindless &&",
                "if !spec.bindless && spec.lod_stats",
                "let forbidden = if TABLE_PROBE",
                "emit::fixed_binding(&tr.bindings",
            ],
        ),
        "emit.texel_access" => ordered(
            FORMAT_PLAN,
            &[
                "if !texel.is_empty()",
                "out.forms.push((i, Form::Texel))",
                "for a in texel",
                "out.texels.push(TexelAccess { pc: a.pc, res: i",
            ],
        ),
        "emit.wave_any" => {
            vote && ordered(
                TRANSLATOR,
                &[
                    "if tr.lockstep && !tr.wave_masks && tr.uniformity.divergent_branches.contains(&ins.pc)",
                    "tr.wave_any(",
                ],
            )
        }
        "emit.wave_ballot" => {
            vote && once(TRANSLATOR, "tr.own_bit = Some(")
                && ordered(
                    TRANSLATOR,
                    &[
                        "match self.own_bit {",
                        "Some(_) if self.complete.contains(&pc)",
                        "if self.sg_waves {",
                        "self.subgroup_ballot(c)",
                        "self.wave_ballot(c)",
                    ],
                )
        }
        _ => false,
    }
}

const OPERAND_CLASSES: &[(&str, &str)] = &[("specialized", "retained-operands")];

fn classes_for(predicate: &str) -> &'static [(&'static str, &'static str)] {
    if predicate == "emit.pops_operand" {
        OPERAND_CLASSES
    } else {
        CLASSES
    }
}

fn executable(classes: &[(&str, &str)], premises: &str) -> bool {
    let Some(predicate) = DOMAINS
        .iter()
        .find_map(|&(predicate, text, _)| (text == premises).then_some(predicate))
    else {
        return false;
    };
    classes == classes_for(predicate) && proved(predicate)
}

pub(super) fn proofs(entries: &[registry::Entry<'static>]) -> Vec<DomainProof<'static>> {
    DOMAINS
        .iter()
        .map(|&(predicate, premises, exclusion)| {
            let entry = entries
                .iter()
                .find(|entry| {
                    entry.binding.predicate == predicate
                        && entry.class == classes_for(predicate)[0].1
                })
                .unwrap_or_else(|| panic!("missing one-sided emission binding for {predicate}"));
            DomainProof {
                row: entry.row,
                direction: Direction::PassesForAll,
                predicate,
                branch: entry.binding.branch,
                source: entry.source,
                premises,
                classes: classes_for(predicate),
                exclusion,
                test: entry.proof,
                executable,
                earlier_stop: None,
                stop_inputs: &[],
            }
        })
        .collect()
}
