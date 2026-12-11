//! Bridge between the replay report and the RDNA translator's visitors.

use super::{Outcome, Scope, wiftrans};
use crate::gpu::{
    native_frame::compute::{At, content_hash},
    offer, offer_modes,
};
use ash::vk;
use rdna::analysis::{Plan, Seeds};
use rdna::translate::{
    SgFrame, Spec, Stage,
    floatmode::FloatMode,
    posexport::Offer,
    what_if::{self, Bounded, ComputeMemoryInputs, EmissionInputs, LastGroupSubgroup, Masked, NativeEmission, NativeEmissionMode, NativePredicate, OpcodeDomain, OpcodeSet, Projection, SubgroupBranch, Verdict, Visit},
};
use std::{collections::HashMap, sync::Arc};

pub(crate) fn record(scope: &mut Scope, at: At, part: u8, check: Visit) {
    let memory_survey = record_memory_shadow(scope, check);
    let outcome = match check.verdict {
        Verdict::Exact(pass) if memory_survey => Outcome::Assumed {
            pass,
            proof: "memory_lowering_survey",
        },
        Verdict::Exact(pass) => Outcome::Exact(pass),
        Verdict::Native(check) => Outcome::RdnaNative(check),
        Verdict::Opcodes(domain) => Outcome::RdnaOpcodes(domain),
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
    analysis: HashMap<(u16, u16, Seeds), (Arc<Plan>, Arc<[Visit]>)>,
    vgprs: Option<Arc<[Visit]>>,
    wave_or: Vec<(Spec, SgFrame, Arc<[Visit]>)>,
    pops_instructions: [Option<Arc<[Visit]>>; 3],
    pops: Vec<(Spec, Arc<[Visit]>, Option<u32>)>,
    subgroup_waves: Vec<(ComputeMemoryInputs, Option<SubgroupOffer>, Arc<[Arc<str>]>)>,
    emission: Vec<(EmissionCacheKey, Arc<[Visit]>)>,
    image_classes: Vec<(DescriptorClassKey, DescriptorTrials)>,
}

#[derive(Clone)]
pub(super) struct DescriptorTrials {
    pub passed: u128,
    pub failed: u128,
    pub branches: Arc<str>,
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
            analysis: HashMap::new(),
            vgprs: None,
            wave_or: Vec::new(),
            pops_instructions: [None, None, None],
            pops: Vec::new(),
            emission: Vec::new(),
            image_classes: Vec::new(),
            subgroup_waves: Vec::new(),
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
) -> Result<DescriptorTrials, &'static str> {
    use crate::gpu::native_frame::stagedecode::lowering_seal::{Inputs, adopt_lowering};

    let modes = crate::gpu::offer_modes::current();
    let pops_memory_model = modes.pops_memory_model;
    let program = scope.rdna_programs.program(words);
    if let Some((_, result)) = program.image_classes.iter().find(|(key, _)| {
        key.spec == spec && key.plan_key == plan_key && key.resources == resources
            && key.pops_memory_model == pops_memory_model
    }) {
        return Ok(result.clone());
    }
    let key = DescriptorClassKey { spec: spec.clone(), plan_key, resources: resources.to_vec(), pops_memory_model };
    const MAX_TRIALS: usize = 4096;
    let trials = resources.iter().try_fold(1usize, |product, domain| {
        domain.len().checked_mul(product).filter(|&size| size != 0 && size <= MAX_TRIALS)
    }).ok_or("probe_descriptor_trial_budget")?;
    let mut choices = vec![0; resources.len()];
    spec.resources = resources.iter().map(|domain| domain[0]).collect();
    let mut passing = 0u128;
    let mut failing = 0u128;
    let mut branches = String::with_capacity(trials);
    loop {
        let inputs = Inputs { modes, code, plan, spec: &spec };
        let result = adopt_lowering(
            &mut rdna::seal::Evaluation::off(), inputs, None::<fn(Visit)>, |branch| {
                branches.push(match branch {
                    "translation.stage.lowering.module" => 'M',
                    "translation.stage.lowering.refusal" => 'R',
                    _ => unreachable!("unregistered native lowering branch"),
                });
            },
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
    let result = DescriptorTrials { passed: passing, failed: failing, branches: branches.into() };
    program.image_classes.push((key, result.clone()));
    Ok(result)
}

pub(crate) fn analysis(
    scope: &mut Scope, at: At, part: u8, words: &[u32], code: &[rdna::Inst],
    user_sgprs: u16, user_base: u16, seeds: Seeds,
) -> Arc<Plan> {
    let program = scope.rdna_programs.program(words);
    let (plan, rows) = program.analysis.entry((user_sgprs, user_base, seeds)).or_insert_with(|| {
        let mut rows = Vec::new();
        let plan = what_if::pops_checks::analyze(code, user_sgprs, user_base, &seeds, |row| rows.push(row));
        (Arc::new(plan), rows.into())
    });
    let (plan, rows) = (Arc::clone(plan), Arc::clone(rows));
    for &row in rows.iter() {
        record(scope, at, part, row);
    }
    plan
}

pub(crate) fn vgprs(scope: &mut Scope, at: At, part: u8, words: &[u32], insts: &[rdna::Inst]) {
    let program = scope.rdna_programs.program(words);
    let rows = Arc::clone(program.vgprs.get_or_insert_with(|| {
        let mut rows = Vec::new();
        rdna::vgprs::what_if_bounded(insts, |row| rows.push(row));
        rdna::vgprs::what_if_opcodes(insts, |row| rows.push(row));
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
    let family = match stage {
        Stage::Vertex => 0,
        Stage::Fragment => 1,
        Stage::Compute => 2,
    };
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
    control: Option<u32>,
) {
    let program = scope.rdna_programs.program(words);
    let (rows, required) = if let Some((_, rows, required)) = program.pops.iter().find(|(key, _, _)| key == spec) {
        (Arc::clone(rows), *required)
    } else {
        let mut rows = Vec::new();
        let required = what_if::pops_protocol(insts, spec, |row| rows.push(row));
        let rows: Arc<[Visit]> = rows.into();
        program.pops.push((spec.clone(), Arc::clone(&rows), required));
        (rows, required)
    };
    for &row in rows.iter() {
        record(scope, at, part, row);
    }
    if let Some(required) = required {
        what_if::pops_delivery(required, control, |row| record(scope, at, part, row));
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
        let outcome = match row.verdict {
            Verdict::Exact(pass) => Outcome::Selector {
                taken: pass,
                route: "wave_or_proof",
            },
            Verdict::Native(check) => Outcome::RdnaWaveProof(check),
            Verdict::Projected(domain) => Outcome::RdnaWaveProjection(domain),
            Verdict::Masked(domain) => Outcome::RdnaWaveMasked(domain),
            Verdict::Residual(reason) => Outcome::Unresolved(reason),
            _ => unreachable!("wave-OR visit has no other outcomes"),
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

pub(crate) fn semantics(scope: &mut Scope, at: At, part: u8, outputs: Option<&[u32]>, inputs: Option<&[u32]>) {
    what_if::semantic_inputs(outputs, inputs, |row| record(scope, at, part, row));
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

pub(crate) fn memory_and_sampler_checks(
    scope: &mut Scope,
    at: At,
    part: u8,
    code: &[rdna::Inst],
    stage: Stage,
    plan: Option<&rdna::analysis::Plan>,
    spec: Option<&Spec>,
) {
    what_if::sampler_checks(code, stage, plan, spec, |row| record(scope, at, part, row));
    what_if::memory_lowering(code, stage, plan, spec, |marked| memory_row(scope, at, part, marked));
}

fn memory_survey_row(id: &str) -> Option<rdna::seal::RowKey<'static>> {
    use std::sync::OnceLock;
    type SurveyRows = HashMap<&'static str, rdna::seal::RowKey<'static>>;
    static ROWS: OnceLock<SurveyRows> = OnceLock::new();
    ROWS.get_or_init(|| {
        include_str!("../catalogue/wiftrans.tsv").lines().skip(1).filter_map(|line| {
            let mut fields = line.split('\t');
            let owner = fields.next()?;
            if !owner.starts_with("crates/rdna/src/translate/mem.rs::") {
                return None;
            }
            let check = fields.next()?;
            let prerequisite = fields.next()?;
            Some((check, rdna::seal::RowKey {
                family: "wiftrans", owner, check, prerequisite, part: "0",
            }))
        }).collect()
    }).get(id).copied()
}

fn record_memory_shadow(scope: &mut Scope, row: Visit) -> bool {
    // The projected domains and missing-premise reports explain the replay.
    // Only the native translator's consumed decisions can enter the seal audit.
    use rdna::seal::{Estimate, PartitionVisit, SurveyVisit};
    let Some(key) = memory_survey_row(row.site.id) else { return false };
    {
        match row.verdict {
            Verdict::Projected(domain) => scope.seal_memory_shadows.partition(PartitionVisit {
                row: key,
                class: domain.fields,
                kind: "encoding",
            }),
            Verdict::Exact(pass) | Verdict::Assumed { pass, .. } => {
                scope.seal_memory_shadows.estimate(Estimate {
                    row: key,
                    outcome: if pass { rdna::seal::Outcome::Pass } else { rdna::seal::Outcome::Fail },
                    premises: "memory-lowering survey operands",
                });
            }
            _ => scope.seal_memory_shadows.survey(SurveyVisit {
                row: key,
                operand: row.site.refusal,
            }),
        }
    }
    true
}

fn memory_row(scope: &mut Scope, at: At, part: u8, surveyed: what_if::MemoryVisit) {
    let row = surveyed.visit();
    if surveyed.selector {
        record_memory_shadow(scope, row);
        let outcome = match row.verdict {
            Verdict::Exact(passed) | Verdict::Assumed { pass: passed, .. } => Outcome::Selector {
                taken: !passed, route: "geometry_shader_per_vertex_inputs",
            },
            Verdict::Projected(domain) => Outcome::Selector {
                taken: domain.applicable_bits & !domain.pass_bits != 0,
                route: "geometry_shader_per_vertex_inputs_possible",
            },
            _ => unreachable!("memory selectors carry proof or field-domain facts"),
        };
        wiftrans::record(scope, at, wiftrans::Check::Rdna(row.site), part, outcome, row.operand, row.site.refusal);
    } else if matches!(row.verdict, Verdict::Projected(_)) {
        scope.guarded(at, "memory_lowering_operand_domain", |scope| record(scope, at, part, row));
    } else {
        record(scope, at, part, row);
    }
}

pub(super) fn compute_memory_checks(
    scope: &mut Scope,
    at: At,
    part: u8,
    words: &[u32],
    code: &[rdna::Inst],
    plan: Option<&rdna::analysis::Plan>,
    inputs: ComputeMemoryInputs,
) {
    what_if::sampler_checks(code, Stage::Compute, plan, None, |row| record(scope, at, part, row));
    what_if::compute_memory_lowering(code, plan, inputs, |marked| memory_row(scope, at, part, marked));

    let offer = offer::shader_current().map(|offer| SubgroupOffer::read(&offer.report, offer_modes::current()));
    let diagnostic = scope.rdna_programs.subgroup_diagnostic(words, code, inputs, offer);
    scope.shader_checks.detail(at, part, &diagnostic);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SubgroupOffer {
    lanes: u32,
    full: bool,
    stages: vk::ShaderStageFlags,
    operations: vk::SubgroupFeatureFlags,
}

impl SubgroupOffer {
    fn read(report: &offer::Report, modes: &offer_modes::Modes) -> Self {
        let compute = vk::ShaderStageFlags::COMPUTE;
        let lanes = modes.stage_lanes(compute);
        Self {
            lanes,
            full: lanes != 0 && modes.compute_lanes == lanes,
            stages: report.limits.subgroup_supported_stages,
            operations: report.limits.subgroup_supported_operations,
        }
    }
}

fn subgroup_wave_shader_proof(
    code: &[rdna::Inst], inputs: ComputeMemoryInputs, offer: Option<SubgroupOffer>,
) -> Result<(), &'static str> {
    what_if::subgroup_wave_structure(code, inputs)?;
    let offer = offer.ok_or("compute_subgroup_device_report_unavailable")?;
    // Vulkan VkPhysicalDeviceSubgroupProperties: subgroupSize is "the default
    // number of invocations in each subgroup"; supportedStages and
    // supportedOperations constrain which subgroup instructions may be used.
    // Vulkan Shaders / Full Subgroups: "subgroups must be launched with all
    // invocations active" when required. Here X is exactly one 64-lane wave.
    if !offer.stages.contains(vk::ShaderStageFlags::COMPUTE) {
        return Err("compute_subgroup_stage_unoffered");
    }
    if offer.lanes != 64 {
        return Err("compute_subgroup_wave64_size_unoffered");
    }
    if !offer.full {
        return Err("compute_subgroup_full_launch_unoffered");
    }
    // VkSubgroupFeatureFlagBits maps BASIC to GroupNonUniform and ARITHMETIC
    // to GroupNonUniformArithmetic. The emitter's subgroup_ballot reduces
    // the low and high wave-mask words with OpGroupNonUniformBitwiseOr.
    if !offer.operations.contains(vk::SubgroupFeatureFlags::BASIC | vk::SubgroupFeatureFlags::ARITHMETIC) {
        return Err("compute_subgroup_wave_mask_operations_unoffered");
    }
    Ok(())
}

fn last_group_detail(inputs: ComputeMemoryInputs, last: LastGroupSubgroup) -> Option<Arc<str>> {
    const PREDICATE: &str = "compute.subgroup.last_group";
    const SOURCE: &str = "AMD gc_10_3_0_sh_mask.h, RADV radv_get_dispatch_params, Vulkan Full Subgroups";
    const COUNTS: &str = "COMPUTE_NUM_THREAD_X/Y/Z.NUM_THREAD_PARTIAL";
    let field = if inputs.thread_launch.is_some() { "saved_thread_dimensions" } else { COUNTS };
    let describe = |branch: SubgroupBranch| {
        let SubgroupBranch { id, pass, counts, threads, wave_width, waves } = branch;
        let outcome = if pass { "PASS" } else { "FAIL" };
        format!("outcome={outcome} branch={id} counts={counts:?} threads={threads} wave_width={wave_width} waves={waves}")
    };
    let detail = match last {
        LastGroupSubgroup::Disabled => return None,
        LastGroupSubgroup::Refused(reason) => format!(
            "predicate={PREDICATE} mode=REFUSED reason={reason} field={field} num_thread_words={:?} source={SOURCE}",
            inputs.num_thread,
        ),
        LastGroupSubgroup::Exact(branch) => format!(
            "predicate={PREDICATE} mode=EXACT {} field={field} source={SOURCE}", describe(branch),
        ),
        LastGroupSubgroup::Projected { min, max, first, other } => {
            let label = if other.is_some_and(|other| other.pass != first.pass) {
                "DEPENDS"
            } else if first.pass {
                "PASSES-FOR-ALL"
            } else {
                "FAILS-FOR-ALL"
            };
            let mut witnesses = describe(first);
            if let Some(other) = other {
                witnesses.push_str("] [");
                witnesses.push_str(&describe(other));
            }
            format!(
                "predicate={PREDICATE} mode=OVER-VALUES outcome={label} domain={COUNTS} min={min:?} max={max:?} coverage=exact_partition witnesses=[{witnesses}] source={SOURCE}"
            )
        }
    };
    Some(detail.into())
}

impl Programs {
    fn subgroup_diagnostic(
        &mut self, words: &[u32], code: &[rdna::Inst], inputs: ComputeMemoryInputs, offer: Option<SubgroupOffer>,
    ) -> Arc<[Arc<str>]> {
        let cache = &mut self.program(words).subgroup_waves;
        if let Some((_, _, result)) = cache.iter().find(|(old_inputs, old_offer, _)| {
            *old_inputs == inputs && *old_offer == offer
        }) {
            return Arc::clone(result);
        }
        // An exact launch failure decides before the separate shader/device
        // proof, including on Wave32. Keep that proof's refusal visible too.
        let last = inputs.last_group_subgroup();
        let shader_refusal = subgroup_wave_shader_proof(code, inputs, offer).err();
        let launch_refusal = last.refusal();
        let exact_refusal = match last {
            LastGroupSubgroup::Exact(_) | LastGroupSubgroup::Refused(_) => launch_refusal,
            _ => None,
        };
        let result = exact_refusal.or(shader_refusal).or(launch_refusal)
            .unwrap_or("compute_subgroup_wave_mask_proved");
        let mut details = vec![Arc::from(result)];
        details.extend(last_group_detail(inputs, last));
        if let Some(reason) = shader_refusal.filter(|reason| *reason != result) {
            details.push(format!("predicate=compute.subgroup.wave_mask_structure mode=REFUSED reason={reason}").into());
        }
        let details: Arc<[Arc<str>]> = details.into();
        cache.push((inputs, offer, Arc::clone(&details)));
        details
    }
}

pub(crate) fn replay_translation(
    code: &[rdna::Inst], plan: &rdna::analysis::Plan, spec: &Spec,
) -> Result<rdna::translate::Output, String> {
    let stage = match spec.stage {
        Stage::Vertex => vk::ShaderStageFlags::VERTEX,
        Stage::Fragment => vk::ShaderStageFlags::FRAGMENT,
        Stage::Compute => vk::ShaderStageFlags::COMPUTE,
    };
    let modes = offer_modes::current();
    what_if::translate_for_replay(code, plan, spec, modes.frame(stage), modes.stage_lanes(stage), modes.pops_memory_model)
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

pub(super) fn describe_native(check: NativePredicate, reason: &str) -> String {
    use std::fmt::Write;
    let label = if check.passed() { "PASS" } else { "FAIL" };
    let mut text = if check.uniform_domain() {
        format!(
            "mode=OVER-VALUES outcome=PASSES-FOR-ALL native_predicate=true coverage=proved_program_structure assumption={:?} domain={:?} reason={reason}",
            check.assumption().unwrap_or("-"), check.program_structure().unwrap_or("-"),
        )
    } else {
        match check.assumption() {
            Some(proof) => format!("mode=ASSUMED({proof}) outcome={label} native_predicate=true reason={reason}"),
            None => format!("mode=EXACT outcome={label} native_predicate=true reason={reason}"),
        }
    };
    if !check.uniform_domain() && let Some(structure) = check.program_structure() {
        let _ = write!(text, " structure={structure}");
    }
    if let Some(branch) = check.branch_id() {
        let _ = write!(text, " branch={branch} branch_id={branch} branch_outcome={label}");
    }
    text
}

pub(super) fn describe_opcodes(domain: &OpcodeDomain, reason: &str) -> String {
    let ranges = |set: &OpcodeSet| {
        use std::fmt::Write;
        let has = |n: u16| set[usize::from(n / 64)] & (1 << (n % 64)) != 0;
        let mut text = String::new();
        let mut n = 0;
        while n < domain.encodings {
            if !has(n) {
                n += 1;
                continue;
            }
            let first = n;
            n += 1;
            while n < domain.encodings && has(n) {
                n += 1;
            }
            if !text.is_empty() {
                text.push(',');
            }
            let _ = write!(text, "{first:#x}");
            if n - 1 != first {
                let _ = write!(text, "..={:#x}", n - 1);
            }
        }
        if text.is_empty() { "-".into() } else { text }
    };
    let pass = ranges(&domain.pass);
    let fail = ranges(&domain.fail);
    let label = match (pass.as_str(), fail.as_str()) {
        ("-", "-") => "N/A",
        ("-", _) => "FAILS-FOR-ALL",
        (_, "-") => "PASSES-FOR-ALL",
        _ => "DEPENDS",
    };
    format!(
        "mode=OVER-VALUES outcome={label} domain={}:0..={:#x} path={} held={:?} coverage=applicable_opcodes pass={pass} fail={fail} reason={reason}",
        domain.format, domain.encodings - 1, domain.path, domain.held,
    )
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

    // V_CMP_LT_F32 vcc, v0, v1; V_MOV_B32 v0, vcc_lo; S_ENDPGM.
    fn mask_shader() -> [u32; 3] {
        let cmp = rdna::tables::VOPC.iter().find(|(_, name)| *name == "v_cmp_lt_f32").unwrap().0;
        [0x7c00_0000 | u32::from(cmp) << 17 | 1 << 9 | 256, 0x7e00_026a, 0xbf81_0000]
    }

    fn wave64_report() -> offer::Report {
        let mut report = offer::Report::everything();
        report.limits.subgroup_size = 64;
        report.limits.min_subgroup_size = 64;
        report.limits.max_subgroup_size = 64;
        report
    }

    fn subgroup_offer(report: &offer::Report) -> SubgroupOffer {
        let offer = offer::Offer { report: report.clone() };
        let modes = offer_modes::modes(&offer, &crate::gpu::spirv_code::FloatFacts::NONE);
        SubgroupOffer::read(report, &modes)
    }

    fn wave_inputs() -> ComputeMemoryInputs {
        ComputeMemoryInputs {
            rsrc2: Some(1 << 10), num_thread: [Some(64), Some(1), Some(1)],
            partial_tg_en: false, thread_launch: None, wave64: true,
        }
    }

    #[test]
    fn subgroup_wave_mask_proof_requires_the_reported_size_stage_operations_and_full_launch() {
        let code = rdna::decode_native_program(&mask_shader()).unwrap();
        let inputs = wave_inputs();
        let report = wave64_report();
        let evaluate = |inputs, offer| subgroup_wave_shader_proof(&code, inputs, offer);
        let proof = |r: &offer::Report| evaluate(inputs, Some(subgroup_offer(r)));
        assert_eq!(proof(&report), Ok(()));
        let offer = Some(subgroup_offer(&report));
        for (inputs, reason) in [
            (ComputeMemoryInputs { wave64: false, ..inputs }, "compute_subgroup_wave32_unsupported"),
            (ComputeMemoryInputs { num_thread: [Some(32), Some(2), Some(1)], ..inputs }, "compute_subgroup_single_full_wave_unproved"),
            (ComputeMemoryInputs { num_thread: [None; 3], ..inputs }, "compute_subgroup_local_size_unproved"),
            (ComputeMemoryInputs { rsrc2: None, ..inputs }, "compute_subgroup_rsrc2_unproved"),
            (ComputeMemoryInputs { rsrc2: Some(1 << 15), ..inputs }, "compute_subgroup_lds_allocated"),
        ] {
            assert_eq!(evaluate(inputs, offer), Err(reason));
        }
        assert_eq!(evaluate(inputs, None), Err("compute_subgroup_device_report_unavailable"));

        let mut changed = report.clone();
        changed.limits.subgroup_supported_stages = vk::ShaderStageFlags::FRAGMENT;
        assert_eq!(proof(&changed), Err("compute_subgroup_stage_unoffered"));
        assert_eq!(proof(&offer::Report::everything()), Err("compute_subgroup_wave64_size_unoffered"));
        changed = report.clone();
        changed.limits.min_subgroup_size = 32;
        assert_eq!(proof(&changed), Err("compute_subgroup_wave64_size_unoffered"));
        for missing in [vk::SubgroupFeatureFlags::BASIC, vk::SubgroupFeatureFlags::ARITHMETIC] {
            changed = report.clone();
            changed.limits.subgroup_supported_operations &= !missing;
            assert_eq!(proof(&changed), Err("compute_subgroup_wave_mask_operations_unoffered"));
        }
        changed = report;
        changed.features.compute_full_subgroups = false;
        assert_eq!(proof(&changed), Err("compute_subgroup_full_launch_unoffered"));
    }

    #[test]
    fn subgroup_wave_mask_cache_checks_the_last_group_before_proving_the_dispatch() {
        let words = mask_shader();
        let code = rdna::decode_native_program(&words).unwrap();
        let offer = Some(subgroup_offer(&wave64_report()));
        let mut cache = Programs::default();
        let mut run = |inputs| cache.subgroup_diagnostic(&words, &code, inputs, offer);
        let launch = |tail: u32, partial_tg_en| ComputeMemoryInputs {
            num_thread: [Some(64 | tail << 16), Some(1 | 1 << 16), Some(1 | 1 << 16)],
            partial_tg_en,
            ..wave_inputs()
        };
        let regular = run(launch(63, false));
        let full_edge = run(launch(64, true));
        let short_edge = run(launch(63, true));
        assert_eq!(regular.len(), 1);
        assert_eq!(regular[0].as_ref(), "compute_subgroup_wave_mask_proved");
        assert_eq!(full_edge[0].as_ref(), "compute_subgroup_wave_mask_proved");
        assert_eq!(short_edge[0].as_ref(), "compute_subgroup_partial_group_not_full");
        assert!(full_edge[1].contains("outcome=PASS branch=compute.subgroup.last_group.full counts=[64, 1, 1]"));
        assert!(short_edge[1].contains("outcome=FAIL branch=compute.subgroup.last_group.incomplete counts=[63, 1, 1]"));
        assert!(Arc::ptr_eq(&short_edge, &run(launch(63, true))));

        let invalid = run(launch(0, true));
        assert_eq!(invalid[0].as_ref(), "compute_num_thread_partial_outside_full");
        assert!(invalid[1].contains("mode=REFUSED"));
        let mut unknown = launch(64, true);
        unknown.num_thread[0] = None;
        let unknown = run(unknown);
        assert_eq!(unknown[0].as_ref(), "compute_subgroup_local_size_unproved");
        assert!(unknown[1].contains("mode=OVER-VALUES outcome=DEPENDS"));
    }

    #[test]
    fn wave32_alignment_failure_decides_the_proof_and_preserves_the_shader_refusal() {
        let words = mask_shader();
        let code = rdna::decode_native_program(&words).unwrap();
        let mut programs = Programs::default();
        let inputs = ComputeMemoryInputs {
            num_thread: [Some(64), Some(2), Some(1)], wave64: false, ..wave_inputs()
        };
        let mut run = |end: [u32; 3]| {
            programs.subgroup_diagnostic(&words, &code, inputs.with_thread_dimensions(end.map(Some), [Some(0); 3]), None)
        };
        let pass = run([32, 2, 1]);
        let fail = run([31, 2, 1]);
        assert_eq!(pass[0].as_ref(), "compute_subgroup_wave32_unsupported");
        assert_eq!(fail[0].as_ref(), "compute_subgroup_partial_group_not_full");
        assert!(pass[1].starts_with("predicate=compute.subgroup.last_group mode=EXACT outcome=PASS branch=compute.subgroup.last_group.full "));
        assert!(fail[1].starts_with("predicate=compute.subgroup.last_group mode=EXACT outcome=FAIL branch=compute.subgroup.last_group.incomplete "));
        assert!(pass[1].contains("wave_width=32"));
        assert!(fail[1].contains("wave_width=32"));
        assert!(fail[2].contains("mode=REFUSED reason=compute_subgroup_wave32_unsupported"));
        // A different total dispatch size with the same tail has the same proof.
        assert!(Arc::ptr_eq(&fail, &run([95, 4, 1])));
        let absent = programs.subgroup_diagnostic(&words, &code,
            inputs.with_thread_dimensions([None; 3], [Some(0); 3]), None);
        assert_eq!(absent[0].as_ref(), "compute_thread_dimensions_arguments_unproved");
        assert!(absent[2].contains("mode=REFUSED reason=compute_subgroup_wave32_unsupported"));
    }

    #[test]
    fn replay_diagnostics_follow_shader_words_and_structure_across_guest_locations() {
        use crate::gpu::native_pass::direct::store::compute::{ComputeRegs, native_spec};

        let inputs = wave_inputs();
        let offer = Some(subgroup_offer(&wave64_report()));
        let mut programs = Programs::default();
        let words = mask_shader();
        let empty = [0xbf81_0000];
        let mut evaluate = |words: &[u32], address| {
            let code = rdna::decode_native_program(words).unwrap();
            let plan = rdna::analysis::analyze_native(&code, 0, 0, &Default::default());
            let regs = ComputeRegs { rsrc1: 0, rsrc2: 1 << 10, num_thread: [64, 1, 1] };
            let mut spec = native_spec(&regs, true, Vec::new());
            spec.code_base = address;
            let translated = replay_translation(&code, &plan, &spec).unwrap();
            (programs.subgroup_diagnostic(words, &code, inputs, offer), translated)
        };
        let (mask, first) = evaluate(&words, 0x10000);
        let (plain, plain_translation) = evaluate(&empty, 0x10000);
        let (relocated, second) = evaluate(&words, 0x20000);
        assert_eq!(mask[0].as_ref(), "compute_subgroup_wave_mask_proved");
        assert_eq!(plain[0].as_ref(), "compute_subgroup_mask_value_unused");
        assert!(Arc::ptr_eq(&mask, &relocated));
        assert!(first.wave_masks && !plain_translation.wave_masks);
        assert_eq!(first.spirv, second.spirv);
        assert_eq!(first.warnings, second.warnings);
        assert!(!first.sg_waves && !second.sg_waves);
    }

    #[test]
    fn memory_lowering_report_labels_warning_as_survey_and_keeps_opcode_domain() {
        let at = At { queue: 0, submit: 2, seq: 3, packet: 0x1000 };
        let words = [0xe200_0000, 0x8000_0000, 0xbf81_0000];
        let code = rdna::decode_native_program(&words).unwrap();
        let plan = rdna::analysis::analyze(&code, 4, 0);
        let mut scope = Scope::default();
        memory_and_sampler_checks(&mut scope, at, 0, &code, Stage::Compute, Some(&plan), None);
        let mut report = String::new();
        scope.canonical(&Frame::new(0));
        scope.report(0, &mut report, &mut Summary::default());
        assert!(report.contains("check=site.2eb0448bf6a7.1 "), "{report}");
        assert!(report.contains("mode=ASSUMED(memory_lowering_survey) outcome=FAIL reason=buffer_formatted_load_d16_unsupported"), "{report}");
        assert!(report.contains("domain=\"MUBUF.OP 128..191\""), "{report}");
        assert!(report.contains("visited_unregistered=0"), "{report}");
    }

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

    #[test]
    fn native_predicate_report_keeps_reused_analysis_and_the_proved_pops_domain() {
        use crate::gpu::native_frame::stagedecode::{DeviceFacts, common_spec_of};
        let at = At { queue: 0, submit: 1, seq: 1, packet: 0x1000 };
        let next = At { seq: 2, packet: 0x1004, ..at };
        let third = At { seq: 3, packet: 0x1008, ..at };
        let mut scope = Scope::default();
        // s_load_dword s8, s[0:1], 0. Only the proved user-data pair changes.
        let words = [0xf400_0200, u32::from(rdna::OP_NULL) << 25, 0xbf81_0000];
        let code = rdna::decode_native_program(&words).unwrap();
        let analyze = |scope: &mut Scope, site, users| {
            analysis(scope, site, 0, &words, &code, users, 0, Seeds::default())
        };
        let good = analyze(&mut scope, at, 2);
        let bad = analyze(&mut scope, next, 0);
        let reused = analyze(&mut scope, third, 2);
        assert!(good.errors.is_empty());
        assert_eq!(bad.errors.len(), 1);
        assert!(Arc::ptr_eq(&good, &reused));

        let words = [0xbf9e_0000];
        let code = rdna::decode_native_program(&words).unwrap();
        let spec = common_spec_of(&DeviceFacts::default(), Stage::Fragment);
        pops_protocol(&mut scope, at, 1, &words, &code, &spec, None);

        let mut report = String::new();
        scope.canonical(&Frame::new(0));
        scope.report(0, &mut report, &mut Summary::default());
        let templates = |id: &'static str| {
            report.lines().filter(move |row| row.starts_with(id)).map(|row| {
                let id = row.split_ascii_whitespace().find(|word| word.starts_with("template=")).unwrap();
                report.lines().find(|line| line.strip_prefix(id).is_some_and(|rest| rest.starts_with(' '))).unwrap()
            })
        };
        assert_eq!(templates("check=site.2f1b0ac324d6.1 ").filter(|l| l.contains("outcome=PASS")).count(), 2);
        assert_eq!(templates("check=site.2f1b0ac324d6.1 ").filter(|l| l.contains("outcome=FAIL")).count(), 1);
        assert!(templates("check=site.c46f020341c4.1 ").any(|line| {
            line.contains("outcome=PASSES-FOR-ALL native_predicate=true")
                && line.contains("USER_SGPR_and_USER_SGPR_MSB_cover_0..63")
        }), "{report}");
        assert!(report.contains("visited_unregistered=0"), "{report}");
    }

    #[test]
    fn rdna_report_names_one_sided_and_incomplete_lowering_rows() {
        use crate::gpu::native_frame::stagedecode::{DeviceFacts, common_spec_of};

        let at = At { queue: 0, submit: 1, seq: 2, packet: 0x1000 };
        let words = [0xc800_0000 | 2 << 18 | 1, 0xbf81_0000];
        let code = rdna::decode_native_program(&words).unwrap();
        let mut scope = Scope::default();
        vgprs(&mut scope, at, 1, &words, &code);

        let words = [0xbf8d_0001, 0xbf81_0000]; // S_SETHALT is unlowered.
        let code = rdna::decode_native_program(&words).unwrap();
        let spec = common_spec_of(&DeviceFacts::default(), Stage::Vertex);
        let plan = rdna::analysis::analyze(&code, 0, 0);
        let mut visits = Vec::new();
        what_if::translate_observed(&code, &plan, &spec, SgFrame::Exact32, 32, false, &mut visits).unwrap();
        for visit in visits {
            record(&mut scope, at, 1, visit);
        }
        what_if::lowering_unavailable(&code, "test_stage_unproved", |v| {
            record(&mut scope, At { seq: 3, ..at }, 1, v)
        });
        scope.canonical(&Frame::new(0));
        let mut text = String::new();
        scope.report(0, &mut text, &mut Summary::default());
        assert!(text.contains("outcome=PASSES-FOR-ALL domain=VINTRP.OP:0..=0x3"), "{text}");
        assert!(text.contains("outcome=FAILS-FOR-ALL domain=\"all callers of alu::unsupported"), "{text}");
        assert!(text.contains("test_stage_unproved"), "{text}");
        assert!(text.contains("visited_unregistered=0"), "{text}");
    }
}
