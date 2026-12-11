//! Evaluate a rule from its own inputs when native emission cannot reach it.

use super::*;
use crate::analysis::ResKind;
use crate::translate::{ResSpec, fmtplan::Form, mem, pops, preflight};
use std::collections::BTreeSet;

pub struct EmissionInputs<'a> {
    pub stage: Stage,
    pub plan: Option<&'a Plan>,
    /// The stage and binding form, when known. The resource list may still
    /// be incomplete; missing image types are reported as residuals.
    pub spec: Option<&'a Spec>,
    pub wave64: Option<bool>,
    pub local: Option<[u32; 3]>,
    pub pops_memory_model: bool,
    /// A structural prefix from a failed native decode has instruction
    /// boundaries but cannot prove any whole-program control-flow fact.
    pub prefix_only: bool,
    /// The premise of a candidate specialization, if it is one of several
    /// possible forms of the recorded shader.
    pub spec_assumption: Option<&'static str>,
}

pub(super) const AFTER_REFUSAL: &str =
    "earlier lowering refusals are repaired without changing this rule's inputs";
const NEED_SPEC: &str = "stage_or_binding_specialization_unproved";
const NEED_RESOURCES: &str = "resource_plan_or_image_specialization_unproved";
const NEED_POPS: &str = "pops_protocol_region_unproved";
const OMITTED_BODY: &str =
    "the refused instructions leave this builder predicate's inputs unchanged";

pub(super) fn conditional(mut row: Visit, premise: &'static str) -> Visit {
    if let Verdict::NativeEmission(NativeEmission(
        mode @ NativeEmissionMode::AssumeProof { .. },
        mut premises,
        decision,
    )) = row.verdict
    {
        if let Some(slot) = premises.iter_mut().find(|slot| slot.is_none()) {
            *slot = Some(premise);
        }
        row.verdict = Verdict::NativeEmission(NativeEmission(mode, premises, decision));
    }
    shadow_visit(row)
}

pub(super) fn after_refusal(
    code: &[Inst],
    inputs: EmissionInputs<'_>,
    seen: &mut Vec<Visit>,
    frame: SgFrame,
    subgroup_lanes: u32,
) {
    // Keep the actual result and every occurrence reached by the native
    // builder. The independent evaluator never writes to that builder.
    let mut visited: BTreeSet<_> = seen.iter().filter_map(key).collect();
    independent(code, &inputs, Some((frame, subgroup_lanes)), |row| {
        if key(&row).is_none_or(|key| visited.insert(key)) {
            seen.push(conditional(row, AFTER_REFUSAL));
        }
    });
}

fn key(row: &Visit) -> Option<(&'static str, Option<u64>, NativeEmissionMode)> {
    match row.verdict {
        Verdict::NativeEmission(check) => Some((row.site.id, row.operand, check.mode())),
        _ => None,
    }
}

/// Visit the same emission rules when only a subset of specialization is
/// available. A decoded field can still be checked exactly. An unknown
/// layout or builder value is left open with the reason it cannot be read.
pub fn emission_inputs(code: &[Inst], inputs: EmissionInputs<'_>, mut visit: impl FnMut(Visit)) {
    independent(code, &inputs, None, |row| {
        visit(
            inputs
                .spec_assumption
                .map_or(row, |premise| conditional(row, premise)),
        );
    });
}

/// Replay can know the subgroup offer and a partial stage/resource spec even
/// when strict translation cannot produce an output from them.
pub fn emission_inputs_with_builder(
    code: &[Inst],
    inputs: EmissionInputs<'_>,
    frame: SgFrame,
    subgroup_lanes: u32,
    mut visit: impl FnMut(Visit),
) {
    independent(code, &inputs, Some((frame, subgroup_lanes)), |row| {
        visit(inputs.spec_assumption.map_or(row, |p| conditional(row, p)));
    });
}

fn independent(
    code: &[Inst],
    inputs: &EmissionInputs<'_>,
    frame: Option<(SgFrame, u32)>,
    mut visit: impl FnMut(Visit),
) {
    if code.is_empty() {
        return;
    }
    let mut decided = BTreeSet::new();
    let mut report = |row: Visit| {
        if let Verdict::NativeEmission(evidence) = row.verdict {
            decided.insert(evidence.decision().predicate);
        }
        visit(shadow_visit(row));
    };
    let missing = match (inputs.plan, inputs.spec, frame, inputs.prefix_only) {
        (_, _, _, true) => Some("native_instruction_stream_refused"),
        (Some(plan), Some(spec), Some((frame, lanes)), false) => builder(
            code,
            plan,
            spec,
            frame,
            lanes,
            inputs.pops_memory_model,
            &mut report,
        ),
        (_, None, _, false) => Some(NEED_SPEC),
        (None, _, _, false) => Some("native_builder_resource_plan_unproved"),
        (_, _, None, false) => Some("native_builder_subgroup_frame_unproved"),
    };
    inspect(code, inputs, &mut report);
    if let Some(missing) = missing {
        builder_residuals(
            inputs,
            &mut ReportEmission(|row: Visit| {
                if !decided.contains(row.site.id) {
                    visit(row);
                }
            }),
            missing,
        );
    }
}

struct ShadowBuilder<'a> {
    visit: &'a mut dyn FnMut(Visit),
    skipped: &'a BTreeSet<u32>,
    refused: &'a mut Option<u32>,
    missing: &'a mut Option<&'static str>,
}

impl EmissionHook for ShadowBuilder<'_> {
    type Seal = crate::seal::Off;
    const ACTIVE: bool = true;
    const SHADOW: bool = true;

    fn visit(&mut self, row: Visit) {
        // A rebuilt attempt includes the same program and CFG. Only the
        // refused instruction fragments were omitted from the private body.
        let row = if (!self.skipped.is_empty() || self.missing.is_some())
            && row.site != &FIXED_BINDINGS.site
            && row.site != &PARTIAL_SUBGROUP.site
        {
            conditional(row, OMITTED_BODY)
        } else {
            row
        };
        (self.visit)(row);
    }

    fn skip_instruction(&self, pc: u32) -> bool {
        self.skipped.contains(&pc)
    }

    fn instruction_refused(&mut self, pc: u32) {
        *self.refused = Some(pc);
    }

    fn missing_builder_input(&mut self, reason: &'static str) {
        self.missing.get_or_insert(reason);
    }

    fn builder_inputs_missing(&self) -> bool {
        !self.skipped.is_empty() || self.missing.is_some()
    }
}

fn builder(
    code: &[Inst],
    plan: &Plan,
    spec: &Spec,
    frame: SgFrame,
    lanes: u32,
    pops_memory_model: bool,
    visit: &mut dyn FnMut(Visit),
) -> Option<&'static str> {
    let mut skipped = BTreeSet::new();
    loop {
        let mut refused = None;
        let mut missing = None;
        let hook = ShadowBuilder {
            visit,
            skipped: &skipped,
            refused: &mut refused,
            missing: &mut missing,
        };
        let result = translate::translate_emission(
            code,
            plan,
            spec,
            frame,
            lanes,
            true,
            pops_memory_model,
            hook,
        );
        if result
            .as_ref()
            .err()
            .is_some_and(|reason| reason == SHADOW_FINISHED)
        {
            return missing.or_else(|| {
                (!skipped.is_empty()).then_some("refused_instruction_builder_operands_unavailable")
            });
        }
        // Restart with a clean builder. A refused instruction may have
        // inserted blocks, values and caches before returning its error.
        // Omitting it only at emission preserves the program analysis,
        // including block boundaries and all branch targets.
        if !refused.is_some_and(|pc| skipped.insert(pc)) {
            return Some(missing.unwrap_or("native_builder_entry_or_control_flow_unproved"));
        }
    }
}

fn residual(proofs: &[&'static Proof], reason: &'static str, hook: &mut impl EmissionHook) {
    for p in proofs {
        hook.visit(Visit {
            site: &p.site,
            operand: None,
            verdict: Verdict::Residual(reason),
        });
    }
}

fn inspect(code: &[Inst], inputs: &EmissionInputs<'_>, visit: impl FnMut(Visit)) {
    let mut hook = ReportEmission(visit);
    if code.is_empty() {
        return;
    }
    for inst in code {
        instruction_fields(inst, &mut hook);
    }
    if inputs.prefix_only {
        for inst in code {
            for source in normalized_sources(inst, inst.base_name().unwrap_or(""))
                .into_iter()
                .flatten()
            {
                operand(inst, source, inputs.stage, true, &mut hook);
            }
        }
        stage_rules(code, inputs, &mut hook);
        resource_rules(code, inputs.spec, inputs.plan, &mut hook);
        residual(
            &[
                POPS_ORDER,
                POPS_MEMORY,
                POPS_STRUCTURED,
                APPEND_ATTEMPT,
                APPEND_FALLBACK,
                SG_WAVE_FALLBACK,
                ELECTION_FALLBACK,
                MASK_ENV,
                SG_WAVE_ENV,
                LOCKSTEP_ENV,
            ],
            "native_instruction_stream_refused",
            &mut hook,
        );
        return;
    }
    let spec = inputs.spec;
    let plan = inputs.plan;
    let region = match spec {
        Some(spec) => pops::prepare(code, spec).ok(),
        None if inputs.stage != Stage::Fragment => Some(None),
        None => None,
    };
    let lowered = region.flatten().map(|r| r.body(code));
    let body = lowered.as_deref().unwrap_or(code);

    if let Some(region) = region {
        if region.is_none() || spec.zip(plan).is_some() {
            let order_bad = spec
                .zip(plan)
                .is_some_and(|(s, p)| preflight::pops_memory_order_bad(region, code, p, s));
            POPS_ORDER.accepts(0, !order_bad, &mut hook);
        } else {
            residual(&[POPS_ORDER], NEED_RESOURCES, &mut hook);
        }
        POPS_MEMORY.accepts(
            0,
            !preflight::pops_memory_unoffered(
                region.is_some_and(pops::Region::uses_memory),
                inputs.pops_memory_model,
            ),
            &mut hook,
        );
        if translate::block_starts(body).len() > 1 {
            if let Some(structured) = region
                .is_none()
                .then_some(true)
                .or_else(|| spec.map(|s| translate::uses_structured_body(body, s)))
            {
                POPS_STRUCTURED.accepts(body[0].pc, structured, &mut hook);
            } else {
                residual(&[POPS_STRUCTURED], NEED_SPEC, &mut hook);
            }
        }
    } else {
        residual(
            &[POPS_ORDER, POPS_MEMORY, POPS_STRUCTURED],
            NEED_POPS,
            &mut hook,
        );
    }

    let modes = match spec {
        Some(spec) => {
            let modes = translate::emission_modes::<false, _>(body, spec, &mut hook);
            APPEND_FALLBACK.accepts(0, modes.sg_why.is_none(), &mut hook);
            SG_WAVE_FALLBACK.accepts(0, modes.sg_waves_why.is_none(), &mut hook);
            let elected = modes.wave_masks
                || translate::lane0_elections(body, spec)
                    .keys()
                    .all(|pc| modes.sg.lane0_compares.contains(pc));
            ELECTION_FALLBACK.accepts(0, elected, &mut hook);
            Some(modes)
        }
        None => {
            residual(
                &[
                    APPEND_ATTEMPT,
                    APPEND_FALLBACK,
                    SG_WAVE_FALLBACK,
                    ELECTION_FALLBACK,
                    MASK_ENV,
                    SG_WAVE_ENV,
                    LOCKSTEP_ENV,
                ],
                NEED_SPEC,
                &mut hook,
            );
            None
        }
    };
    if !spec.is_some_and(|s| s.sg_appends && translate::uses_structured_body(body, s))
        && translate::has_append(body)
    {
        match (inputs.wave64, inputs.local) {
            (Some(wave64), Some(local)) => {
                append_proofs(body, inputs.stage, wave64, local, |row| {
                    hook.visit(conditional(row, "subgroup append lowering is selected"));
                });
            }
            _ if inputs.stage != Stage::Compute => {
                APPEND_STAGE.accepts(0, false, &mut hook);
            }
            _ => residual(
                &[
                    APPEND_STAGE,
                    APPEND_PAIR,
                    APPEND_UNIFORM_RESULT,
                    APPEND_EXEC_WRITE,
                    APPEND_EXEC_COPY,
                    APPEND_ELECTION_WRITE,
                    APPEND_AND_BLOCK,
                    APPEND_ELECTION_FORM,
                    APPEND_COMPARE_BLOCK,
                    APPEND_PRESENT,
                    APPEND_BALLOT_USES,
                    APPEND_BALLOT_BLOCK,
                    APPEND_BALLOT_UNIFORM,
                    APPEND_LANE_RESULT,
                ],
                "compute_wave_or_group_geometry_unproved",
                &mut hook,
            ),
        }
    }
    stage_rules(body, inputs, &mut hook);
    resource_rules(body, spec, plan, &mut hook);
    control_flow(body, inputs.stage, spec, modes.as_ref(), &mut hook);
}

pub(in crate::translate) fn instruction_fields(ins: &Inst, hook: &mut impl EmissionHook) {
    if let crate::Ext::Sdwa(word) = ins.ext {
        let _ = sdwa_fields(ins, word, hook);
    }
    match ins.enc {
        Enc::Flat | Enc::Scratch | Enc::Global => {
            let _ = flat_segment(ins, hook);
        }
        Enc::Vintrp => {
            let _ = vintrp_fields(ins, hook);
        }
        Enc::Mimg => {
            let _ = image_dmask(ins, ins.name().unwrap_or(""), hook);
        }
        Enc::Exp => {
            let _ = export_fields(ins, hook);
        }
        _ => {}
    }
}

fn stage_rules(code: &[Inst], inputs: &EmissionInputs<'_>, hook: &mut impl EmissionHook) {
    let Some(spec) = inputs.spec else {
        residual(
            &[FIXED_BATCHED, RING_BATCHED, FIXED_INPUTS],
            NEED_SPEC,
            hook,
        );
        if inputs.stage == Stage::Fragment {
            residual(&[CYL_WRAP, BATCH_INPUT, EARLY_DEPTH], NEED_SPEC, hook);
        }
        return;
    };
    FIXED_BATCHED.accepts(0, !preflight::fixed_batched(spec), hook);
    CYL_WRAP.accepts(0, !preflight::wrap_unoffered(spec), hook);
    if spec.stage == Stage::Fragment {
        if spec.batched {
            BATCH_INPUT.accepts(0, batch_input_ok(spec), hook);
        }
        // The production consumer reads the builder's depth/stencil outputs
        // and dropped stencil flag. Without that builder result the only
        // partition it distinguishes is whether their disjunction is true.
        // An EXP encoding alone cannot prove that the builder wrote an output.
        if spec.tests_declare == translate::TestsDeclare::Nothing {
            EARLY_DEPTH.accepts(0, early_depth_ok(spec, false), hook);
        } else {
            for (exports, proof) in [
                (false, "the builder produces no depth, stencil or dropped stencil output"),
                (true, "the builder produces a depth, stencil or dropped stencil output"),
            ] {
                EARLY_DEPTH.accepts(0, early_depth_ok(spec, exports),
                    &mut ReportEmission(|row| hook.visit(conditional(row, proof))));
            }
        }
    }
    if let Some(plan) = inputs.plan {
        let ring = translate::emission_ring_writes(plan, spec);
        RING_BATCHED.accepts(0, !preflight::ring_batched(ring, spec), hook);
        if spec.bindless {
            fixed_inputs(code, spec, plan, hook);
        }
    } else {
        if spec.batched {
            residual(&[RING_BATCHED], NEED_RESOURCES, hook);
        }
        if spec.bindless {
            residual(&[FIXED_INPUTS], NEED_RESOURCES, hook);
        }
    }
}

fn resource_rules(
    code: &[Inst],
    spec: Option<&Spec>,
    plan: Option<&Plan>,
    hook: &mut impl EmissionHook,
) {
    let (Some(spec), Some(plan)) = (spec, plan) else {
        residual(
            &[
                RESOLVED_RESOURCE,
                IMAGE_CLASS,
                IMAGE_EMIT_CLASS,
                TABLE_DIMENSION,
                TABLE_LOAD_FIXED,
                TABLE_LOAD_PUSH,
                TEXEL_OFFSET,
                VERTEX_LIMIT,
                TEXEL_ACCESS,
                SAMPLER_FIXED,
                SAMPLER_PUSH,
            ],
            NEED_RESOURCES,
            hook,
        );
        return;
    };
    let mut image_facts = None;
    for (index, res) in plan.resources.iter().enumerate() {
        if index < 64 {
            RESOLVED_RESOURCE.accepts(
                index as u32,
                !preflight::bad_resolved_resource(plan, spec, index),
                hook,
            );
        }
        match res.kind {
            ResKind::Image => {
                let Some(ResSpec::Image { class, dim, .. }) = preflight::image_spec(spec, index)
                else {
                    residual(&[IMAGE_CLASS, IMAGE_EMIT_CLASS], NEED_RESOURCES, hook);
                    continue;
                };
                if *dim != translate::ImageDim::D3OrD2 || res.written {
                    IMAGE_CLASS.accepts(
                        index as u32,
                        !preflight::image_class_unusable(*class, *dim, || {
                            image_facts
                                .get_or_insert_with(|| translate::mimg_facts(code, plan))
                                .get(&index)
                                .is_some_and(translate::MimgFacts::class_agnostic)
                        }),
                        hook,
                    );
                }
            }
            ResKind::ImageTable => {
                if spec.bindless {
                    if let Some(ResSpec::Image { dim, .. }) = preflight::image_spec(spec, index) {
                        TABLE_DIMENSION.accepts(
                            index as u32,
                            !preflight::table_dimension_unusable(*dim, true),
                            hook,
                        );
                    } else {
                        residual(&[TABLE_DIMENSION], NEED_RESOURCES, hook);
                    }
                }
                let rule = if spec.bindless {
                    TABLE_LOAD_FIXED
                } else {
                    TABLE_LOAD_PUSH
                };
                let _ = rule.get(index as u32, preflight::table_load(res).ok(), hook);
            }
            _ => {}
        }
    }
    for inst in code.iter().filter(|i| i.enc == Enc::Mimg) {
        let name = inst.name().unwrap_or("");
        if !name.starts_with("image_sample")
            && !name.starts_with("image_gather4")
            && name != "image_get_lod"
        {
            continue;
        }
        if let Some((_, Some(sampler))) = preflight::resource(plan, inst) {
            let rule = if spec.bindless {
                SAMPLER_FIXED
            } else {
                SAMPLER_PUSH
            };
            rule.accepts(
                sampler as u32,
                plan.resources
                    .get(sampler)
                    .is_some_and(|r| r.kind == ResKind::Sampler),
                hook,
            );
        }
    }
    if !spec.resources.iter().any(|r| {
        matches!(
            r,
            ResSpec::Buffer {
                format: translate::FORMAT_NATIVE,
                ..
            }
        )
    }) {
        if plan
            .resources
            .iter()
            .enumerate()
            .any(|(i, r)| r.kind == ResKind::Buffer && spec.resources.get(i).is_none())
        {
            residual(
                &[TEXEL_OFFSET, VERTEX_LIMIT, TEXEL_ACCESS],
                NEED_RESOURCES,
                hook,
            );
        }
        return;
    }
    match fmtplan::format_plan(code, plan, spec.stage == Stage::Vertex) {
        Ok(form) => {
            TEXEL_OFFSET.accepts(
                0,
                !preflight::dynamic_texel_unaddressable(&form, spec),
                hook,
            );
            for attr in &form.attrs {
                let past = spec
                    .vertex_input_limit
                    .is_some_and(|limit| attr.past(limit));
                VERTEX_LIMIT.accepts(attr.pc, !past || spec.bindless && spec.addresses, hook);
            }
            for &(index, kind) in &form.forms {
                if kind == Form::Texel {
                    let _ = texel_access(&form, index, hook);
                }
            }
        }
        Err(why) => residual(&[TEXEL_OFFSET, VERTEX_LIMIT, TEXEL_ACCESS], why, hook),
    }
}

fn control_flow(
    code: &[Inst],
    stage: Stage,
    spec: Option<&Spec>,
    modes: Option<&translate::EmissionModes>,
    hook: &mut impl EmissionHook,
) {
    let mut uniformity = crate::uniform::analyze(code);
    if modes.is_some_and(|m| m.lockstep) {
        uniformity.set_lockstep();
    }
    let starts = translate::block_starts(code);
    let mut first = 0;
    for (index, inst) in code.iter().enumerate() {
        if starts.contains(&inst.pc) {
            first = index;
        }
        let name = inst.base_name().unwrap_or("");
        if inst.branch_target().is_some() {
            if modes.is_some_and(|m| m.lockstep && !m.wave_masks)
                && uniformity.divergent_branches.contains(&inst.pc)
            {
                if matches!(name, "s_cbranch_scc0" | "s_cbranch_scc1") {
                    SCC_DEFINITION.accepts(
                        inst.pc,
                        code[first..index]
                            .iter()
                            .rev()
                            .any(crate::uniform::writes_scc),
                        hook,
                    );
                }
            } else {
                direct_branch(inst, name, hook);
            }
        }
        for source in normalized_sources(inst, name).into_iter().flatten() {
            operand(inst, source, stage, true, hook);
        }
        if let (Stage::Compute, Some(spec)) = (stage, spec) {
            let ds = inst.enc == Enc::Ds && !inst.ds_gds();
            let ds_exchange = ds
                && matches!(
                    name,
                    "ds_swizzle_b32" | "ds_bpermute_b32" | "ds_permute_b32"
                );
            let exchange = matches!(inst.ext, crate::Ext::Dpp8(..) | crate::Ext::Dpp16(_))
                || matches!(name, "v_permlane16_b32" | "v_permlanex16_b32")
                || ds_exchange && spec.lane_identity;
            if exchange {
                LANE_EXCHANGE.accepts(inst.pc, uniformity.is_uniform(inst.pc), hook);
            }
            if ds && !ds_exchange && mem::lds_dwords(spec.cs_rsrc2) != 0 {
                LDS_ORDER.accepts(inst.pc, uniformity.is_uniform(inst.pc), hook);
            }
        }
    }
}

fn normalized_sources(inst: &Inst, name: &str) -> [Option<u16>; 3] {
    use Enc::*;
    match inst.enc {
        Sop1 if !name.is_empty()
            && !matches!(name, "s_getpc_b64" | "s_cbranch_join" | "s_rfe_restore_b64") =>
        {
            [Some(inst.ssrc0()), None, None]
        }
        Sop2 | Sopc if !name.is_empty() => [Some(inst.ssrc0()), Some(inst.ssrc1()), None],
        Smem if name.starts_with("s_load_") || name.starts_with("s_buffer_load_") => {
            [Some(inst.smem_soffset()), None, None]
        }
        Mubuf | Mtbuf if !name.is_empty() => [Some(inst.buf_soffset()), None, None],
        Vop1 | Vop2 | Vopc | Vop3 | Vop3p => {
            let Some(widths) = crate::vgprs::valu_source_widths(inst) else {
                return [None; 3];
            };
            let slots = pops::scalar_slots(inst);
            std::array::from_fn(|i| {
                (widths[i] != 0 && slots[i] != crate::OP_NULL).then_some(slots[i])
            })
        }
        _ => [None; 3],
    }
}

fn builder_residuals(
    inputs: &EmissionInputs<'_>,
    hook: &mut impl EmissionHook,
    missing: &'static str,
) {
    residual(
        &[
            LABEL_BLOCK,
            LABEL_ID,
            LOOP_BLOCK,
            LOOP_LABEL,
            WARN_UNIQUE,
            SGPR_INDEX_OFFSET,
        ],
        missing,
        hook,
    );
    if inputs.spec.is_none_or(|spec| spec.batched) {
        residual(
            &[
                SGPR_LOAD_BLOCK,
                SGPR_HOIST_TABLE,
                SGPR_ENTRY_BLOCK,
                SGPR_ENTRY_OFFSET,
                SGPR_UNIFORM,
                SGPR_SPLIT_OFFSET,
                SGPR_HOIST_FUNCTION,
            ],
            missing,
            hook,
        );
    }
    if inputs.spec.is_none_or(|spec| spec.bindless) {
        residual(&[FIXED_BINDINGS], missing, hook);
    }
    if inputs.spec.is_none_or(|spec| spec.sg_appends) {
        residual(&[LEADER_READ, LEADER_WRITE], missing, hook);
    }
    residual(&[FIRST_LANE], missing, hook);
    if inputs.stage == Stage::Compute {
        residual(&[WAVE_BALLOT, WAVE_ANY, PARTIAL_SUBGROUP], missing, hook);
        if inputs.spec.is_none() {
            residual(&[LANE_EXCHANGE, LDS_ORDER, SCC_DEFINITION], NEED_SPEC, hook);
        }
    }
}
