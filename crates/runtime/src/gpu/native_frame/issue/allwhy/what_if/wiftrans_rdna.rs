//! Bridge between the replay report and the RDNA translator's visitors.

use super::{Outcome, Scope, wiftrans};
use crate::gpu::native_frame::compute::{At, content_hash};
use rdna::translate::{
    SgFrame, Spec, Stage,
    floatmode::FloatMode,
    posexport::Offer,
    what_if::{self, Bounded, EmissionInputs, Masked, NativeEmission, NativeEmissionMode, Projection, Verdict, Visit},
};
use std::{collections::HashMap, sync::Arc};

fn record(scope: &mut Scope, at: At, part: u8, check: Visit) {
    let outcome = match check.verdict {
        Verdict::Exact(pass) => Outcome::Exact(pass),
        Verdict::Assumed { pass, proof } => Outcome::Assumed { pass, proof },
        Verdict::NotApplicable(selector) => Outcome::NotApplicable(selector),
        Verdict::Projected(domain) => Outcome::RdnaProjection(domain),
        Verdict::Masked(domain) => Outcome::RdnaMasked(domain),
        Verdict::Bounded(domain) => Outcome::RdnaBounded(domain),
        Verdict::Residual(reason) => Outcome::Unresolved(reason),
        Verdict::NativeEmission(check) => Outcome::RdnaEmission(check),
    };
    wiftrans::record(
        scope,
        at,
        wiftrans::Check::Rdna(check.site),
        part,
        outcome,
        check.operand,
        check.site.refusal,
    );
}

pub(crate) fn emission(scope: &mut Scope, at: At, part: u8, rows: &[Visit]) {
    for &row in rows {
        record(scope, at, part, row);
    }
}

pub(crate) fn graphics_emission(scope: &mut Scope, at: At, part: u8, words: &[u32], code: &[rdna::Inst], plan_key: Option<(u16, u16)>, inputs: EmissionInputs<'_>) {
    cached_emission(scope, at, part, words, code, EmissionCacheKind::Graphics(plan_key), inputs);
}

pub(crate) fn translate_emission(
    code: &[rdna::Inst],
    plan: &rdna::analysis::Plan,
    spec: &Spec,
    visit: impl FnMut(Visit),
) -> rdna::translate::R<rdna::translate::Output> {
    let flags = match spec.stage {
        Stage::Vertex => ash::vk::ShaderStageFlags::VERTEX,
        Stage::Fragment => ash::vk::ShaderStageFlags::FRAGMENT,
        Stage::Compute => ash::vk::ShaderStageFlags::COMPUTE,
    };
    let modes = crate::gpu::offer_modes::current();
    what_if::emission(code, plan, spec, modes.frame(flags), modes.stage_lanes(flags), modes.pops_memory_model, visit)
}

pub(super) fn describe_emission(check: NativeEmission, reason: &str) -> String {
    let decision = check.decision();
    let branch = if decision.pass { "pass" } else { "fail" };
    let kind = if decision.is_production() { "native" } else { "shadow" };
    match check.mode() {
        NativeEmissionMode::AssumeProof { pass, proof, advisory } => {
            let result = if pass { "PASS" } else { "FAIL" };
            let prerequisite: String = check.prerequisites().into_iter().flatten().map(|p| format!(" prerequisite={p:?}")).collect();
            format!("mode=ASSUMED({proof:?}) outcome={result} predicate={kind} branch={}:{branch} advisory={advisory}{prerequisite} reason={reason}", decision.predicate)
        }
        NativeEmissionMode::Encodings { actual_pass, domain } => {
            let result = describe_projection(domain, reason);
            format!("{result} predicate={kind} branch={}:{branch} actual_pass={actual_pass}", decision.predicate)
        }
    }
}

pub(super) fn emission_category(check: NativeEmission, conditional: bool) -> Option<u8> {
    match check.mode() {
        NativeEmissionMode::AssumeProof { pass: false, advisory: false, .. } => Some(2),
        NativeEmissionMode::Encodings { domain, .. } => category(domain, conditional),
        _ => None,
    }
}

#[derive(Default)]
pub(super) struct Programs {
    entries: HashMap<u64, Vec<Program>>,
}

struct Program {
    words: Box<[u32]>,
    decoder: Arc<[Visit]>,
    vgprs: Option<Arc<[Visit]>>,
    wave_or: Vec<(Spec, SgFrame, Arc<[Visit]>)>,
    pops_instructions: [Option<Arc<[Visit]>>; 2],
    pops: Vec<(Spec, Arc<[Visit]>)>,
    emission: Vec<(EmissionCacheKey, Arc<[Visit]>)>,
    image_classes: Vec<(DescriptorClassKey, (u128, u128))>,
}

#[derive(PartialEq, Eq)]
struct DescriptorClassKey {
    spec: Spec,
    plan_key: Option<(u16, rdna::analysis::Seeds)>,
    resources: Vec<Vec<rdna::translate::ResSpec>>,
    pops_memory_model: bool,
}

#[derive(PartialEq, Eq)]
enum EmissionCacheKind {
    Graphics(Option<(u16, u16)>),
    Compute(Option<(u16, rdna::analysis::Seeds)>),
}

#[derive(PartialEq, Eq)]
struct EmissionCacheKey {
    kind: EmissionCacheKind,
    stage: Stage,
    spec: Option<Spec>,
    wave64: Option<bool>,
    local: Option<[u32; 3]>,
    usable_plan: bool,
    pops_memory_model: bool,
    prefix_only: bool,
    assumption: Option<&'static str>,
}

impl Programs {
    fn program(&mut self, words: &[u32]) -> &mut Program {
        let entries = self.entries.entry(content_hash(words)).or_default();
        let index = entries
            .iter()
            .position(|entry| entry.words.as_ref() == words);
        if let Some(index) = index {
            return &mut entries[index];
        }
        let mut rows = Vec::new();
        let _ = what_if::program_words(words, |row| rows.push(row));
        entries.push(Program {
            words: words.into(),
            decoder: rows.into(),
            vgprs: None,
            wave_or: Vec::new(),
            pops_instructions: [None, None],
            pops: Vec::new(),
            emission: Vec::new(),
            image_classes: Vec::new(),
        });
        entries.last_mut().unwrap()
    }
}

pub(crate) fn program_words(scope: &mut Scope, at: At, part: u8, words: &[u32]) {
    let rows = Arc::clone(&scope.rdna_programs.program(words).decoder);
    for &row in rows.iter() {
        record(scope, at, part, row);
    }
}

pub(crate) fn compute_emission(
    scope: &mut Scope,
    at: At,
    part: u8,
    words: &[u32],
    insts: &[rdna::Inst],
    plan_key: Option<(u16, rdna::analysis::Seeds)>,
    inputs: EmissionInputs<'_>,
) {
    cached_emission(scope, at, part, words, insts, EmissionCacheKind::Compute(plan_key), inputs);
}

fn cached_emission(
    scope: &mut Scope, at: At, part: u8, words: &[u32], insts: &[rdna::Inst], kind: EmissionCacheKind, inputs: EmissionInputs<'_>,
) {
    let program = scope.rdna_programs.program(words);
    let compute = matches!(kind, EmissionCacheKind::Compute(_));
    let key = EmissionCacheKey { kind, stage: inputs.stage, spec: inputs.spec.cloned(), wave64: inputs.wave64, local: inputs.local,
        usable_plan: inputs.plan.is_some(), pops_memory_model: inputs.pops_memory_model, prefix_only: inputs.prefix_only, assumption: inputs.spec_assumption };
    let rows = if let Some((_, rows)) = program.emission.iter().find(|(cached, _)| *cached == key) {
        Arc::clone(rows)
    } else {
        let mut rows = Vec::new();
        if compute && !inputs.prefix_only && let (Some(plan), Some(spec), Some(proof)) = (inputs.plan, inputs.spec, inputs.spec_assumption)
            && plan.errors.is_empty() && spec.resources.len() == plan.resources.len()
        {
            let modes = crate::gpu::offer_modes::current();
            let stage = ash::vk::ShaderStageFlags::COMPUTE;
            what_if::emission_candidate(insts, plan, spec, modes.frame(stage), modes.stage_lanes(stage),
                inputs.pops_memory_model, proof, |row| rows.push(row));
        } else {
            let modes = crate::gpu::offer_modes::current();
            let stage = match inputs.stage {
                Stage::Vertex => ash::vk::ShaderStageFlags::VERTEX,
                Stage::Fragment => ash::vk::ShaderStageFlags::FRAGMENT,
                Stage::Compute => ash::vk::ShaderStageFlags::COMPUTE,
            };
            what_if::emission_inputs_with_builder(insts, inputs, modes.frame(stage), modes.stage_lanes(stage), |row| rows.push(row));
        }
        let rows: Arc<[Visit]> = rows.into();
        program.emission.push((key, Arc::clone(&rows)));
        rows
    };
    emission(scope, at, part, &rows);
}

/// The entire product is needed: a native refusal in one resource can hide
/// another resource's deciding branch. Only the original builder's result
/// classifies a case. The independently evaluated shadow traces have no vote.
pub(super) fn compute_descriptor_classes(
    scope: &mut Scope,
    words: &[u32],
    code: &[rdna::Inst],
    plan: &rdna::analysis::Plan,
    plan_key: Option<(u16, rdna::analysis::Seeds)>,
    mut spec: Spec,
    resources: &[Vec<rdna::translate::ResSpec>],
    pops_memory_model: bool,
) -> (u128, u128) {
    let program = scope.rdna_programs.program(words);
    if let Some((_, result)) = program.image_classes.iter().find(|(key, _)| {
        key.spec == spec && key.plan_key == plan_key && key.resources == resources
            && key.pops_memory_model == pops_memory_model
    }) {
        return *result;
    }
    let key = DescriptorClassKey { spec: spec.clone(), plan_key, resources: resources.to_vec(), pops_memory_model };
    let modes = crate::gpu::offer_modes::current();
    let stage = ash::vk::ShaderStageFlags::COMPUTE;
    let mut choices = vec![0; resources.len()];
    spec.resources = resources.iter().map(|domain| domain[0]).collect();
    let mut passing = 0u128;
    let mut failing = 0u128;
    loop {
        let result = rdna::translate::translate_for_stage(
            code, plan, &spec, modes.frame(stage), modes.stage_lanes(stage), pops_memory_model,
        );
        if result.is_ok() {
            passing = passing.saturating_add(1);
        } else {
            failing = failing.saturating_add(1);
        }
        // Mixed-radix successor. Changing one slot at a time avoids building
        // the Cartesian product or retaining any of its private SPIR-V.
        let mut next = false;
        for ((index, domain), slot) in choices.iter_mut().zip(resources).zip(&mut spec.resources) {
            *index += 1;
            next = *index < domain.len();
            if !next {
                *index = 0;
            }
            *slot = domain[*index];
            if next {
                break;
            }
        }
        if !next {
            break;
        }
    }
    let result = (passing, failing);
    program.image_classes.push((key, result));
    result
}

pub(crate) fn vgprs(scope: &mut Scope, at: At, part: u8, words: &[u32], insts: &[rdna::Inst]) {
    let program = scope.rdna_programs.program(words);
    let rows = Arc::clone(program.vgprs.get_or_insert_with(|| {
        let mut rows = Vec::new();
        rdna::vgprs::what_if_bounded(insts, |row| rows.push(row));
        rows.into()
    }));
    for &row in rows.iter() {
        record(scope, at, part, row);
    }
}

pub(crate) fn pops_instructions(
    scope: &mut Scope,
    at: At,
    part: u8,
    words: &[u32],
    insts: &[rdna::Inst],
    stage: Stage,
) {
    let program = scope.rdna_programs.program(words);
    let family = usize::from(stage == Stage::Fragment);
    let rows = Arc::clone(program.pops_instructions[family].get_or_insert_with(|| {
        let mut rows = Vec::new();
        what_if::pops_instructions(insts, stage, |row| rows.push(row));
        rows.into()
    }));
    for &row in rows.iter() {
        record(scope, at, part, row);
    }
}

pub(crate) fn pops_protocol(
    scope: &mut Scope,
    at: At,
    part: u8,
    words: &[u32],
    insts: &[rdna::Inst],
    spec: &Spec,
) {
    let program = scope.rdna_programs.program(words);
    let rows = if let Some((_, rows)) = program.pops.iter().find(|(key, _)| key == spec) {
        Arc::clone(rows)
    } else {
        let mut rows = Vec::new();
        what_if::pops_protocol(insts, spec, |row| rows.push(row));
        let rows: Arc<[Visit]> = rows.into();
        program.pops.push((spec.clone(), Arc::clone(&rows)));
        rows
    };
    for &row in rows.iter() {
        record(scope, at, part, row);
    }
}

pub(crate) fn wave_or(
    scope: &mut Scope,
    at: At,
    part: u8,
    words: &[u32],
    insts: &[rdna::Inst],
    spec: &Spec,
    frame: SgFrame,
) {
    if spec.stage != Stage::Fragment || !spec.wave64 || frame != SgFrame::Exact32 {
        return;
    }
    let program = scope.rdna_programs.program(words);
    let rows = if let Some((_, _, rows)) = program
        .wave_or
        .iter()
        .find(|(key, mode, _)| key == spec && *mode == frame)
    {
        Arc::clone(rows)
    } else {
        let mut rows = Vec::new();
        what_if::wave_or(insts, spec, frame, |row| rows.push(row));
        let rows: Arc<[Visit]> = rows.into();
        program
            .wave_or
            .push((spec.clone(), frame, Arc::clone(&rows)));
        rows
    };
    for &row in rows.iter() {
        // An insufficient optional optimization proof does not refuse the
        // stage when the translator can lower the original instruction.
        let outcome = if let Verdict::Exact(pass) = row.verdict {
            Outcome::Selector {
                taken: pass,
                route: "wave_or_proof",
            }
        } else if let Verdict::Residual(reason) = row.verdict {
            Outcome::Unresolved(reason)
        } else {
            unreachable!("wave-OR emits exact proof results or a named residual");
        };
        wiftrans::record(
            scope,
            at,
            wiftrans::Check::Rdna(row.site),
            part,
            outcome,
            row.operand,
            row.site.refusal,
        );
    }
}

pub(crate) fn position_layout(
    scope: &mut Scope,
    at: At,
    part: u8,
    insts: &[rdna::Inst],
    layout: Option<u32>,
    offer: &Offer,
) {
    what_if::position_layout(insts, layout, offer, |check| record(scope, at, part, check));
    what_if::position_exports(insts, layout, |check| record(scope, at, part, check));
}

pub(crate) fn float_mode(
    scope: &mut Scope,
    at: At,
    part: u8,
    insts: &[rdna::Inst],
    stage: Stage,
    rsrc1: Option<u32>,
) {
    let mode = rsrc1.map(|word| FloatMode::from_rsrc1(stage, word));
    what_if::float_mode(insts, mode, |check| record(scope, at, part, check));
}

pub(crate) fn dpp(scope: &mut Scope, at: At, part: u8, code: &[rdna::Inst]) {
    what_if::dpp(code, |row| record(scope, at, part, row));
}

pub(crate) fn lds_size(scope: &mut Scope, at: At, part: u8, rsrc2: Option<u32>) {
    what_if::lds_size(rsrc2, |row| record(scope, at, part, row));
}

pub(crate) fn memory_exports(
    scope: &mut Scope,
    at: At,
    part: u8,
    code: &[rdna::Inst],
    stage: Stage,
    color_format: Option<u32>,
) {
    what_if::memory_exports(code, stage, color_format, |row| {
        record(scope, at, part, row)
    });
}

pub(crate) fn sampler_checks(
    scope: &mut Scope,
    at: At,
    part: u8,
    code: &[rdna::Inst],
    stage: Stage,
    plan: Option<&rdna::analysis::Plan>,
    spec: Option<&Spec>,
) {
    what_if::sampler_checks(code, stage, plan, spec, |row| record(scope, at, part, row));
}

pub(crate) fn resource_layout(
    scope: &mut Scope,
    at: At,
    part: u8,
    code: &[rdna::Inst],
    plan: &rdna::analysis::Plan,
    spec: Option<&Spec>,
) {
    what_if::resource_layout(code, plan, spec, |row| record(scope, at, part, row));
    let formats = |scope: &mut Scope| {
        what_if::buffer_formats(code, plan, spec, |row| record(scope, at, part, row));
    };
    if spec.is_some() {
        formats(scope);
    } else {
        scope.guarded(at, "formatted_buffer_uses_storage_buffer_view", formats);
    }
}

pub(crate) fn preflight(
    scope: &mut Scope,
    at: At,
    part: u8,
    guard: rdna::translate::preflight::Guard,
    program: bool,
) {
    let visit = if program {
        what_if::program_input(guard)
    } else {
        what_if::instruction(guard)
    };
    if let Some(visit) = visit {
        record(scope, at, part, visit);
    }
}

pub(crate) fn formatted_accesses(
    scope: &mut Scope,
    at: At,
    part: u8,
    code: &[rdna::Inst],
    plan: Option<&rdna::analysis::Plan>,
) {
    what_if::formatted_accesses(code, plan, |row| record(scope, at, part, row));
}

pub(super) fn describe_bounded(domain: Bounded, reason: &str) -> String {
    if domain.pass_through >= domain.max {
        format!(
            "mode=OVER-VALUES outcome=PASSES-FOR-ALL domain={:?}:0..={} coverage=exact_partition reason={reason}",
            domain.fields, domain.max
        )
    } else {
        format!(
            "mode=OVER-VALUES outcome=DEPENDS domain={:?}:0..={} pass=0..={} fail={}..={} coverage=exact_partition reason={reason}",
            domain.fields,
            domain.max,
            domain.pass_through,
            domain.pass_through + 1,
            domain.max
        )
    }
}

pub(super) fn describe_masked(domain: Masked, reason: &str) -> String {
    let label = if domain.always_fails() {
        "FAILS-FOR-ALL"
    } else if domain.always_passes() {
        "PASSES-FOR-ALL"
    } else {
        "DEPENDS"
    };
    format!(
        "mode=OVER-VALUES outcome={label} domain={:?} variable_bits={:#x} pass_if=(word&{:#x})=={:#x} coverage=exact_partition reason={reason}",
        domain.fields, domain.variable, domain.mask, domain.expected,
    )
}

pub(super) fn masked_category(domain: Masked, conditional: bool) -> Option<u8> {
    if domain.always_passes() {
        None
    } else if domain.always_fails() {
        Some(if conditional { 2 } else { 1 })
    } else {
        Some(4)
    }
}

pub(super) fn describe_projection(domain: Projection, reason: &str) -> String {
    let failed = domain.applicable_bits & !domain.pass_bits;
    let label = if domain.applicable_bits == 0 {
        "N/A"
    } else if failed == 0 {
        "PASSES-FOR-ALL"
    } else if domain.pass_bits == 0 {
        "FAILS-FOR-ALL"
    } else {
        "DEPENDS"
    };
    format!(
        "mode=OVER-VALUES outcome={label} domain={:?} classes={} applicable_bits={:#x} pass_bits={:#x} fail_bits={failed:#x} coverage=exact_partition reason={reason}",
        domain.fields, domain.encodings, domain.applicable_bits, domain.pass_bits,
    )
}

pub(super) fn category(domain: Projection, conditional: bool) -> Option<u8> {
    let failing = domain.applicable_bits & !domain.pass_bits;
    if failing == 0 {
        return None;
    }
    let universe = u64::MAX >> (64 - domain.encodings);
    Some(if failing == universe {
        if conditional { 2 } else { 1 }
    } else {
        4
    })
}

#[cfg(test)]
pub(super) fn check_templates<'a>(report: &'a str, id: &str) -> Vec<(u8, &'a str)> {
    let check_prefix = format!("check={id} ");
    report.lines().filter_map(|line| {
        let mut fields = line.strip_prefix(&check_prefix)?.split_whitespace();
        let part = fields.next()?.strip_prefix("part=")?.parse().ok()?;
        let template = fields.find_map(|field| field.strip_prefix("template="))?;
        let template_prefix = format!("template={template} ");
        let outcome = report.lines().find_map(|line| line.strip_prefix(&template_prefix))?;
        Some((part, outcome))
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::super::{Frame, Summary};
    use super::*;

    #[test]
    fn rdna_emission_prefix_reports_three_refusals_for_graphics_and_compute() {
        let words = [0xdc30_c00c, 0x0130_0001, 0xc803_fc00, 0xc802_0003, 0xbf81_0000];
        assert_eq!(crate::gpu::native_frame::compute::program_extent(&words), Err("translation_flat_segment_reserved"));
        let mut instructions = Vec::new();
        rdna::visit_native_program(&words, |inst| instructions.push(inst)).unwrap();
        let mut scope = Scope::default();
        for (part, stage) in [(1, Stage::Fragment), (2, Stage::Compute)] {
            let at = At { queue: 0, submit: 2, seq: u64::from(part), packet: 0x1000 };
            let inputs = EmissionInputs { stage, spec: None, plan: None, wave64: None, local: None,
                pops_memory_model: false, prefix_only: true, spec_assumption: None };
            if stage == Stage::Compute {
                compute_emission(&mut scope, at, part, &words, &instructions, None, inputs);
            } else {
                graphics_emission(&mut scope, at, part, &words, &instructions, None, inputs);
            }
        }
        let mut text = String::new();
        scope.canonical(&Frame::new(0));
        scope.report(0, &mut text, &mut Summary::default());
        for id in ["rdna.emission.flat.reserved_segment", "rdna.emission.vintrp.op", "rdna.emission.vintrp.attr", "rdna.emission.vintrp.mov_source"] {
            let failures: Vec<_> = check_templates(&text, id).into_iter()
                .filter_map(|(part, outcome)| outcome.contains("actual_pass=false").then_some(part)).collect();
            assert_eq!(failures, [1, 2], "{id}");
        }
        let flat = check_templates(&text, "rdna.emission.flat.reserved_segment");
        assert!(flat.iter().all(|(_, outcome)| outcome.contains("outcome=FAILS-FOR-ALL domain=\"FLAT SEG=3")));
        assert!(text.contains("stage_or_binding_specialization_unproved"));
    }

    #[test]
    fn rdna_replay_report_keeps_exact_and_projected_occurrences() {
        let at = At {
            queue: 0,
            submit: 2,
            seq: 3,
            packet: 0x1000,
        };
        let next = At {
            seq: 4,
            packet: 0x1004,
            ..at
        };
        let code = [0xf800_00df, 0, 0xbf81_0000];
        let instructions = rdna::decode_native_program(&code).unwrap();
        let mut scope = Scope::default();
        for at in [at, next] {
            program_words(&mut scope, at, 0, &code);
        }
        assert_eq!(
            scope
                .rdna_programs
                .entries
                .values()
                .map(Vec::len)
                .sum::<usize>(),
            1
        );
        position_layout(&mut scope, at, 0, &instructions, None, &Offer::default());
        position_layout(
            &mut scope,
            next,
            0,
            &instructions,
            Some(1 << 21 | 1 << 18),
            &Offer::default(),
        );
        let mut text = String::new();
        scope.canonical(&Frame::new(0));
        scope.report(0, &mut text, &mut Summary::default());
        assert_eq!(text.matches("check=site.9e36f12e0ee0.1 ").count(), 4);
        assert_eq!(text.matches("check=site.7c0715457389.1 ").count(), 2);
        assert!(
            text.contains("mode=EXACT outcome=FAIL reason=vs_out_device:shaderOutputLayer"),
            "{text}"
        );
        assert!(
            text.contains("mode=OVER-VALUES outcome=FAILS-FOR-ALL domain=\"PA_CL_VS_OUT_CNTL"),
            "{text}"
        );
        assert!(
            text.contains("rule=site.7c0715457389.1 stand_in=V source="),
            "{text}"
        );
        assert!(text.contains("visited_unregistered=0"), "{text}");
    }
}
