//! Replay scopes for the native shader emitter's return arms.

use crate::analysis::{Plan, Resource};
use crate::seal::{Evaluation, EvaluationPolicy, Input, On, WitnessBatch};
use crate::{HashMap, Inst};
use rspirv::spirv::Word;

use super::what_if::{
    Visit,
    emit_checks::{BranchForm, EmissionHook, OperandForm},
    pops_checks::Observer,
};
use super::{Output, R, SgFrame, Spec, lodfeed};

pub mod domain;

/// A native consumer has reached this operand during the translation.
#[derive(Clone, Copy)]
pub enum TranslationDecision {
    AdmitLodTable(usize),
    LodTableOffset { instruction_pc: u32, load_pc: u32 },
    Emission { row: &'static str, operand: u64, class: Option<&'static str> },
    Pops { row: &'static str, operand: u64, class: &'static str },
}

struct Trace<'a, F, Related, V> {
    batch: &'a mut WitnessBatch,
    input: F,
    related: Related,
    capture_pops: bool,
    visit: V,
}

impl<F, Related, V> EmissionHook for Trace<'_, F, Related, V>
where
    F: FnMut(TranslationDecision) -> Option<Input>,
    Related: FnMut(&Input) -> Vec<Input>,
    V: FnMut(Visit),
{
    type Seal = On;
    const ACTIVE: bool = false;
    // Collect witnesses using the same lowering as a store reload.
    const LOWERING: bool = false;

    fn visit(&mut self, visit: Visit) {
        (self.visit)(visit);
    }

    fn evaluate<T>(
        &mut self,
        row: &'static str,
        operand: u64,
        decide: impl FnOnce(&mut Evaluation<'_, On>) -> T,
    ) -> T {
        let input = (self.input)(TranslationDecision::Emission { row, operand, class: None });
        evaluate_input(self.batch, input, &mut self.related, decide)
    }

    fn evaluate_case<T>(&mut self, row: &'static str, operand: u64, class: impl FnOnce() -> &'static str,
        decide: impl FnOnce(&mut Evaluation<'_, On>) -> T,
    ) -> T {
        let input = (self.input)(TranslationDecision::Emission { row, operand, class: Some(class()) });
        evaluate_input(self.batch, input, &mut self.related, decide)
    }

    fn lod_table_admission(&mut self, resource: &Resource, index: usize) -> bool {
        if let Some(input) = (self.input)(TranslationDecision::AdmitLodTable(index)) {
            let mut evaluation = Evaluation::<On>::begin(self.batch, || input);
            lodfeed::table_admission_evaluated(&mut evaluation, resource)
        } else {
            lodfeed::table_admission_evaluated(&mut Evaluation::off(), resource)
        }
    }

    fn prepare_pops(&mut self, code: &[Inst], spec: &Spec) -> R<Option<super::pops::Region>> {
        if !self.capture_pops {
            return super::pops::prepare(code, spec);
        }
        super::pops::prepare_traced(code, spec, self.batch, |site, operand, class| {
            (self.input)(TranslationDecision::Pops { row: site.id, operand, class })
                .expect("ordered pixel capture requested without an operand provider")
        })
    }

    fn lod_offset(
        &mut self,
        offsets: &HashMap<u32, Word>,
        instruction_pc: u32,
        load_pc: u32,
    ) -> R<Word> {
        let decision = TranslationDecision::LodTableOffset { instruction_pc, load_pc };
        if let Some(input) = (self.input)(decision) {
            let mut evaluation = Evaluation::<On>::begin(self.batch, || input);
            lodfeed::table_offset_evaluated(&mut evaluation, offsets, instruction_pc, load_pc)
        } else {
            lodfeed::table_offset_evaluated(&mut Evaluation::off(), offsets, instruction_pc, load_pc)
        }
    }

    fn mark_ordered<const REPLAY: bool>(
        &mut self,
        module: &mut rspirv::dr::Module,
        observer: &mut Observer<REPLAY, impl FnMut(Visit)>,
    ) -> R<()> {
        if !self.capture_pops {
            return super::pops::mark_ordered_accesses(module, observer);
        }
        super::pops::mark_ordered_traced(module, self.batch, |site, operand, class| {
            (self.input)(TranslationDecision::Pops { row: site.id, operand, class })
                .expect("ordered pixel capture requested without an operand provider")
        })
    }
}

pub(super) fn evaluate_input<T>(
    batch: &mut WitnessBatch, input: Option<Input>, related: impl FnOnce(&Input) -> Vec<Input>,
    decide: impl FnOnce(&mut Evaluation<'_, On>) -> T,
) -> T {
    let mut evaluation = if let Some(input) = input {
        let related = related(&input);
        Evaluation::begin(batch, || input).with_related_inputs(related)
    } else {
        Evaluation::begin_routed(batch, Vec::new())
    };
    let result = decide(&mut evaluation);
    adopt(&mut evaluation, result)
}

pub(crate) fn input_trace<'a>(
    batch: &'a mut WitnessBatch, mut input: impl FnMut(&'static str, u64) -> Option<Input> + 'a,
) -> impl EmissionHook<Seal = On> + 'a {
    Trace {
        batch,
        input: move |decision| match decision {
            TranslationDecision::Emission { row, operand, .. } => input(row, operand),
            _ => unreachable!("input trace only evaluates input predicates"),
        },
        related: |_: &Input| Vec::new(),
        capture_pops: false,
        visit: |_: Visit| {},
    }
}

#[inline(always)]
fn adopt<P: EvaluationPolicy, T>(evaluation: &mut Evaluation<'_, P>, result: T) -> T {
    crate::consume_decision!(P, evaluation, "emit.consume", result)
}

#[inline(always)]
pub(super) fn translation_result<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, translate: impl FnOnce() -> R<Output>,
) -> R<Output> {
    match translate() {
        Ok(shader) => crate::decide!(P, evaluation, "translation.input.result.pass", Ok(shader)),
        Err(why) => crate::decide!(P, evaluation, "translation.input.result.fail", Err(why)),
    }
}

pub(super) fn evaluate_translation(
    batch: &mut WitnessBatch, input: Option<Input>,
    translate: impl FnOnce(&mut WitnessBatch) -> R<Output>,
) -> R<Output> {
    let Some(input) = input else { return translate(batch) };
    let mut summary = batch.take_scratch();
    let result = evaluate_input(&mut summary, Some(input), |_| Vec::new(), |evaluation| {
        translation_result(evaluation, || translate(batch))
    });
    batch.return_scratch(summary);
    result
}

/// Lower with the normal native policy and collect the reached return arms in
/// the candidate's batch. The caller keeps the batch with the adopted result.
pub fn translate(
    code: &[Inst],
    plan: &Plan,
    spec: &Spec,
    frame: SgFrame,
    subgroup_lanes: u32,
    pops_memory_model: bool,
    batch: &mut WitnessBatch,
    input: impl FnMut(TranslationDecision) -> Input,
) -> R<Output> {
    translate_observed::<false>(
        code, plan, spec, frame, subgroup_lanes, pops_memory_model, batch, input, |_| {},
    )
}

pub fn translate_observed<const REPLAY: bool>(
    code: &[Inst],
    plan: &Plan,
    spec: &Spec,
    frame: SgFrame,
    subgroup_lanes: u32,
    pops_memory_model: bool,
    batch: &mut WitnessBatch,
    mut input: impl FnMut(TranslationDecision) -> Input,
    visit: impl FnMut(Visit),
) -> R<Output> {
    translate_inputs::<REPLAY>(
        code, plan, spec, frame, subgroup_lanes, pops_memory_model, batch,
        true, |decision| Some(input(decision)), |_| Vec::new(), visit,
    )
}

/// Select which input predicates the operand provider can certify. Related rows
/// must describe the same native decision and are bound before it executes.
pub fn translate_inputs<const REPLAY: bool>(
    code: &[Inst], plan: &Plan, spec: &Spec, frame: SgFrame, subgroup_lanes: u32,
    pops_memory_model: bool, batch: &mut WitnessBatch, capture_pops: bool,
    mut input: impl FnMut(TranslationDecision) -> Option<Input>,
    related: impl FnMut(&Input) -> Vec<Input>,
    visit: impl FnMut(Visit),
) -> R<Output> {
    let visit = std::cell::RefCell::new(visit);
    let summary = input(TranslationDecision::Emission { row: "shader.translation.inputs:-", operand: 0, class: None });
    evaluate_translation(batch, summary, |batch| super::translate_with_checks(
            code,
            plan,
            spec,
            frame,
            subgroup_lanes,
            true,
            pops_memory_model,
            Trace {
                batch,
                input,
                related,
                capture_pops,
                visit: |row| visit.borrow_mut()(row),
            },
            &mut Observer::<REPLAY, _>(|row| visit.borrow_mut()(row)),
        ))
}

#[inline(always)]
pub(super) fn program_extent<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, code: &[Inst]) -> bool {
    if !super::preflight::empty_program(code) {
        crate::decide!(P, evaluation, "translation.input.program_extent.pass", true)
    } else {
        false
    }
}

#[inline(always)]
pub(super) fn address_mode<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, spec: &Spec) -> bool {
    if !super::preflight::missing_device_addresses(spec) {
        crate::decide!(P, evaluation, "translation.input.address_mode.pass", true)
    } else {
        crate::decide!(P, evaluation, "translation.input.address_mode.fail", false)
    }
}

#[inline(always)]
pub(super) fn global_lds<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, inst: &Inst) -> bool {
    if !super::preflight::global_lds(inst) {
        crate::decide!(P, evaluation, "translation.input.global_lds.pass", true)
    } else {
        crate::decide!(P, evaluation, "translation.input.global_lds.fail", false)
    }
}

#[inline(always)]
pub(super) fn runtime_image_class<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, class: super::NumClass) -> bool {
    if !super::preflight::runtime_image_without_class(class) {
        crate::decide!(P, evaluation, "translation.input.runtime_image_class.pass", true)
    } else {
        crate::decide!(P, evaluation, "translation.input.runtime_image_class.fail", false)
    }
}

#[inline(always)]
pub(super) fn table_class<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, class: super::NumClass, bindless: bool) -> bool {
    if !super::preflight::table_class_unusable(class, bindless) {
        crate::decide!(P, evaluation, "translation.input.table_class.pass", true)
    } else {
        crate::decide!(P, evaluation, "translation.input.table_class.fail", false)
    }
}

#[inline(always)]
pub(super) fn image_specialization<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, kind: crate::analysis::ResKind, spec: &'a Spec, index: usize,
) -> Option<&'a super::ResSpec> {
    let specialization = super::preflight::image_spec(spec, index);
    match (kind, specialization) {
        (crate::analysis::ResKind::Image | crate::analysis::ResKind::ImageTable, Some(image)) =>
            crate::decide!(P, evaluation, "translation.input.image_specialization.pass", Some(image)),
        (crate::analysis::ResKind::Image | crate::analysis::ResKind::ImageTable, None) =>
            crate::decide!(P, evaluation, "translation.input.image_specialization.fail", None),
        _ => specialization,
    }
}

#[inline(always)]
pub(super) fn format_plan_result<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, result: Result<super::fmtplan::FormatPlan, &'static str>,
) -> Result<super::fmtplan::FormatPlan, &'static str> {
    match result {
        Ok(plan) => crate::decide!(P, evaluation, "translation.input.format_plan.pass", Ok(plan)),
        Err(why) => crate::decide!(P, evaluation, "translation.input.format_plan.fail", Err(why)),
    }
}

#[inline(always)]
pub(super) fn pops_preparation<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, result: R<Option<super::pops::Region>>,
) -> R<Option<super::pops::Region>> {
    match result {
        Ok(region) => crate::decide!(P, evaluation, "translation.input.pops_preparation.pass", Ok(region)),
        Err(why) => crate::decide!(P, evaluation, "translation.input.pops_preparation.fail", Err(why)),
    }
}

#[inline(always)]
pub(super) fn resolved_resource<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    plan: &Plan,
    spec: &Spec,
    index: usize,
) -> bool {
    if !super::preflight::bad_resolved_resource(plan, spec, index) {
        crate::decide!(P, evaluation, "emit.resolved_resource.pass", true)
    } else {
        crate::decide!(P, evaluation, "emit.resolved_resource.fail", false)
    }
}

#[inline(always)]
pub(super) fn pops_order<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    region: Option<super::pops::Region>,
    code: &[Inst],
    plan: &Plan,
    spec: &Spec,
) -> bool {
    if !super::preflight::pops_memory_order_bad(region, code, plan, spec) {
        crate::decide!(P, evaluation, "emit.pops_order.pass", true)
    } else {
        crate::decide!(P, evaluation, "emit.pops_order.fail", false)
    }
}

#[inline(always)]
pub(super) fn pops_memory<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    needs_memory: bool,
    offered: bool,
) -> bool {
    if !super::preflight::pops_memory_unoffered(needs_memory, offered) {
        crate::decide!(P, evaluation, "emit.pops_memory.pass", true)
    } else {
        crate::decide!(P, evaluation, "emit.pops_memory.fail", false)
    }
}

#[inline(always)]
pub(super) fn ring_batched<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    ring_writes: bool,
    spec: &Spec,
) -> bool {
    if !super::preflight::ring_batched(ring_writes, spec) {
        crate::decide!(P, evaluation, "emit.ring_batched.pass", true)
    } else {
        crate::decide!(P, evaluation, "emit.ring_batched.fail", false)
    }
}

#[inline(always)]
pub(super) fn fixed_batched<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    spec: &Spec,
) -> bool {
    if !super::preflight::fixed_batched(spec) {
        crate::decide!(P, evaluation, "emit.fixed_batched.pass", true)
    } else {
        crate::decide!(P, evaluation, "emit.fixed_batched.fail", false)
    }
}

#[inline(always)]
pub(super) fn cyl_wrap<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    spec: &Spec,
) -> bool {
    if !super::preflight::wrap_unoffered(spec) {
        crate::decide!(P, evaluation, "emit.cyl_wrap.pass", true)
    } else {
        crate::decide!(P, evaluation, "emit.cyl_wrap.fail", false)
    }
}

#[inline(always)]
pub(super) fn batch_input<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    spec: &Spec,
) -> bool {
    if super::emit::batch_input_ok(spec) {
        crate::decide!(P, evaluation, "emit.batch_input.pass", true)
    } else {
        crate::decide!(P, evaluation, "emit.batch_input.fail", false)
    }
}

#[inline(always)]
pub(super) fn early_depth<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    spec: &Spec,
    exports: bool,
) -> bool {
    if super::emit::early_depth_ok(spec, exports) {
        crate::decide!(P, evaluation, "emit.early_depth.pass", true)
    } else {
        crate::decide!(P, evaluation, "emit.early_depth.fail", false)
    }
}

#[inline(always)]
pub(super) fn texel_offset<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    form: &super::fmtplan::FormatPlan,
    spec: &Spec,
) -> bool {
    if !super::preflight::dynamic_texel_unaddressable(form, spec) {
        crate::decide!(P, evaluation, "emit.texel_offset.pass", true)
    } else {
        crate::decide!(P, evaluation, "emit.texel_offset.fail", false)
    }
}

#[inline(always)]
pub(super) fn warn_unique<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    warnings: &[String],
    message: &String,
) -> bool {
    if !warnings.contains(message) {
        crate::decide!(P, evaluation, "emit.warn_unique.pass", true)
    } else {
        crate::decide!(P, evaluation, "emit.warn_unique.fail", false)
    }
}

#[inline(always)]
pub(super) fn sampler_fixed<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    samplers: &std::collections::BTreeSet<usize>,
    index: usize,
) -> bool {
    if samplers.contains(&index) {
        crate::decide!(P, evaluation, "emit.sampler_fixed.pass", true)
    } else {
        false
    }
}

#[inline(always)]
pub(super) fn sampler_push<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    samplers: &std::collections::BTreeSet<usize>,
    index: usize,
) -> bool {
    if samplers.contains(&index) {
        crate::decide!(P, evaluation, "emit.sampler_push.pass", true)
    } else {
        false
    }
}

#[inline(always)]
pub(super) fn lane_exchange<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    uniformity: &crate::uniform::Uniformity,
    pc: u32,
) -> bool {
    if uniformity.is_uniform(pc) {
        crate::decide!(P, evaluation, "emit.lane_exchange.pass", true)
    } else {
        crate::decide!(P, evaluation, "emit.lane_exchange.fail", false)
    }
}

#[inline(always)]
pub(super) fn first_lane<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    exchange: bool,
    frame: SgFrame,
) -> bool {
    if exchange || matches!(frame, SgFrame::Refused(_)) {
        crate::decide!(P, evaluation, "emit.first_lane.pass", true)
    } else {
        crate::decide!(P, evaluation, "emit.first_lane.fail", false)
    }
}

#[inline(always)]
pub(super) fn lds_order<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    uniformity: &crate::uniform::Uniformity,
    pc: u32,
) -> bool {
    if uniformity.is_uniform(pc) {
        crate::decide!(P, evaluation, "emit.lds_order.pass", true)
    } else {
        crate::decide!(P, evaluation, "emit.lds_order.fail", false)
    }
}

#[inline(always)]
pub(super) fn pops_structured<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    loops: Option<&[(u32, u32)]>,
    region: Option<super::pops::Region>,
) -> bool {
    if loops.is_some() || region.is_none() {
        crate::decide!(P, evaluation, "emit.pops_structured.pass", true)
    } else {
        false
    }
}

#[inline(always)]
pub(super) fn image_class<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    class: super::NumClass,
    dim: super::ImageDim,
    agnostic: impl FnOnce() -> bool,
) -> bool {
    if !super::preflight::image_class_unusable(class, dim, agnostic) {
        crate::decide!(P, evaluation, "emit.image_class.pass", true)
    } else {
        crate::decide!(P, evaluation, "emit.image_class.fail", false)
    }
}

#[inline(always)]
pub(super) fn table_dimension<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    dim: super::ImageDim,
    bindless: bool,
) -> bool {
    if !super::preflight::table_dimension_unusable(dim, bindless) {
        crate::decide!(P, evaluation, "emit.table_dimension.pass", true)
    } else {
        crate::decide!(P, evaluation, "emit.table_dimension.fail", false)
    }
}

#[inline(always)]
pub(super) fn vertex_limit<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    past: bool,
    spec: &Spec,
) -> bool {
    if !past || spec.bindless && spec.addresses {
        crate::decide!(P, evaluation, "emit.vertex_limit.pass", true)
    } else {
        crate::decide!(P, evaluation, "emit.vertex_limit.fail", false)
    }
}

#[inline(always)]
pub(super) fn label_block<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    value: Option<(usize, usize)>,
) -> Result<(usize, usize), &'static str> {
    match value {
        Some(value) => crate::decide!(P, evaluation, "emit.label_block.pass", Ok(value)),
        None => Err("no block being emitted"),
    }
}

#[inline(always)]
pub(super) fn label_id<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    value: Option<Word>,
) -> Result<Word, &'static str> {
    match value {
        Some(value) => crate::decide!(P, evaluation, "emit.label_id.pass", Ok(value)),
        None => Err("a block without its label"),
    }
}

#[inline(always)]
pub(super) fn leader_write<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    value: Option<Word>,
) -> Result<Word, &'static str> {
    match value {
        Some(value) => crate::decide!(P, evaluation, "emit.leader_write.pass", Ok(value)),
        None => Err("append leader without its variable"),
    }
}

#[inline(always)]
pub(super) fn leader_read<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    value: Option<Word>,
) -> Result<Word, &'static str> {
    match value {
        Some(value) => crate::decide!(P, evaluation, "emit.leader_read.pass", Ok(value)),
        None => Err("append result read without a leader"),
    }
}

#[inline(always)]
pub(super) fn sgpr_load_block<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    value: Option<usize>,
) -> Result<usize, &'static str> {
    match value {
        Some(value) => crate::decide!(P, evaluation, "emit.sgpr_load_block.pass", Ok(value)),
        None => Err("no block being emitted"),
    }
}

#[inline(always)]
pub(super) fn sgpr_hoist_table<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    value: Option<&'a mut super::SgprHoist>,
) -> Result<&'a mut super::SgprHoist, &'static str> {
    match value {
        Some(value) => crate::decide!(P, evaluation, "emit.sgpr_hoist_table.pass", Ok(value)),
        None => Err("no SGPR read table"),
    }
}

#[inline(always)]
pub(super) fn sgpr_hoist_function<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    value: Option<usize>,
) -> Result<usize, &'static str> {
    match value {
        Some(value) => crate::decide!(P, evaluation, "emit.sgpr_hoist_function.pass", Ok(value)),
        None => Err("no function"),
    }
}

#[inline(always)]
pub(super) fn sgpr_entry_block<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    value: Option<&'a mut rspirv::dr::Block>,
) -> Result<&'a mut rspirv::dr::Block, &'static str> {
    match value {
        Some(value) => crate::decide!(P, evaluation, "emit.sgpr_entry_block.pass", Ok(value)),
        None => Err("the entry block of the program"),
    }
}

#[inline(always)]
pub(super) fn sgpr_entry_offset<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    value: Option<usize>,
) -> Result<usize, &'static str> {
    match value {
        Some(value) => crate::decide!(P, evaluation, "emit.sgpr_entry_offset.pass", Ok(value)),
        None => Err("the instruction that makes the command's offset"),
    }
}

#[inline(always)]
pub(super) fn sgpr_uniform<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    value: Option<Word>,
) -> Result<Word, &'static str> {
    match value {
        Some(value) => crate::decide!(P, evaluation, "emit.sgpr_uniform.pass", Ok(value)),
        None => Err("no uniform buffer"),
    }
}

#[inline(always)]
pub(super) fn sgpr_split_offset<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    value: Option<Word>,
) -> Result<Word, &'static str> {
    match value {
        Some(value) => crate::decide!(P, evaluation, "emit.sgpr_split_offset.pass", Ok(value)),
        None => Err("SGPR data read before its offset was loaded"),
    }
}

#[inline(always)]
pub(super) fn sgpr_index_offset<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    value: Option<Word>,
) -> Result<Word, &'static str> {
    match value {
        Some(value) => crate::decide!(P, evaluation, "emit.sgpr_index_offset.pass", Ok(value)),
        None => Err("SGPR data read before its offset was loaded"),
    }
}

#[inline(always)]
pub(super) fn wave_ballot<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    value: Option<(Word, Word, Word)>,
) -> Result<(Word, Word, Word), &'static str> {
    match value {
        Some(value) => crate::decide!(P, evaluation, "emit.wave_ballot.pass", Ok(value)),
        None => Err("wave ballot outside lockstep mode"),
    }
}

#[inline(always)]
pub(super) fn wave_any<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    value: Option<(Word, Word, Word)>,
) -> Result<(Word, Word, Word), &'static str> {
    match value {
        Some(value) => crate::decide!(P, evaluation, "emit.wave_any.pass", Ok(value)),
        None => Err("vote outside lockstep mode"),
    }
}

#[inline(always)]
pub(super) fn loop_label<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    value: Option<Word>,
) -> Result<Word, &'static str> {
    match value {
        Some(value) => crate::decide!(P, evaluation, "emit.loop_label.pass", Ok(value)),
        None => Err("the block being emitted has no label"),
    }
}

#[inline(always)]
pub(super) fn scc_definition<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    value: Option<&'a Inst>,
) -> Result<&'a Inst, &'static str> {
    match value {
        Some(value) => crate::decide!(P, evaluation, "emit.scc_definition.pass", Ok(value)),
        None => crate::decide!(
            P,
            evaluation,
            "emit.scc_definition.fail",
            Err("lane_dependent_scc_definition_outside_block")
        ),
    }
}

#[inline(always)]
pub(super) fn table_load_fixed<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    resource: &Resource,
) -> Result<u32, &'static str> {
    match super::preflight::table_load(resource).ok() {
        Some(value) => crate::decide!(P, evaluation, "emit.table_load_fixed.pass", Ok(value)),
        None => Err("image table without its load"),
    }
}

#[inline(always)]
pub(super) fn table_load_push<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    resource: &Resource,
) -> Result<u32, &'static str> {
    match super::preflight::table_load(resource).ok() {
        Some(value) => crate::decide!(P, evaluation, "emit.table_load_push.pass", Ok(value)),
        None => Err("image table without its load"),
    }
}

#[inline(always)]
pub(super) fn append_stage<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    stage: super::Stage,
    code: &[Inst],
) -> Result<(), &'static str> {
    match (stage == super::Stage::Compute && !code.is_empty()).then_some(()) {
        Some(value) => crate::decide!(P, evaluation, "emit.append_stage.pass", Ok(value)),
        None => crate::decide!(
            P,
            evaluation,
            "emit.append_stage.fail",
            Err("not a compute program")
        ),
    }
}

#[inline(always)]
pub(super) fn append_exec_write<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    code: &[Inst],
    end: usize,
    mut writes_exec: impl FnMut(&Inst) -> bool,
) -> Result<usize, &'static str> {
    match (0..end).rev().take(24).find(|&i| writes_exec(&code[i])) {
        Some(value) => crate::decide!(P, evaluation, "emit.append_exec_write.pass", Ok(value)),
        None => crate::decide!(
            P,
            evaluation,
            "emit.append_exec_write.fail",
            Err("no EXEC write before the atomic")
        ),
    }
}

#[inline(always)]
pub(super) fn append_election_write<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    code: &[Inst],
    end: usize,
    register: u16,
) -> Result<usize, &'static str> {
    match (0..end)
        .rev()
        .take(24)
        .find(|&i| super::writes_sgpr(&code[i], register))
    {
        Some(value) => crate::decide!(P, evaluation, "emit.append_election_write.pass", Ok(value)),
        None => crate::decide!(
            P,
            evaluation,
            "emit.append_election_write.fail",
            Err("no election before the atomic's EXEC")
        ),
    }
}

#[inline(always)]
pub(super) fn append_election_form<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    found: Option<usize>,
) -> Result<usize, &'static str> {
    match found {
        Some(value) => crate::decide!(P, evaluation, "emit.append_election_form.pass", Ok(value)),
        None => crate::decide!(
            P,
            evaluation,
            "emit.append_election_form.fail",
            Err("an election of another form")
        ),
    }
}

#[inline(always)]
pub(super) fn append_present<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    appends: &super::Appends,
) -> Result<(), &'static str> {
    match (!appends.leaders.is_empty()).then_some(()) {
        Some(value) => crate::decide!(P, evaluation, "emit.append_present.pass", Ok(value)),
        None => crate::decide!(P, evaluation, "emit.append_present.fail", Err("no append")),
    }
}

#[inline(always)]
pub(super) fn append_ballot_uses<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    code: &[Inst],
    wave64: bool,
    reads: &crate::HashSet<u32>,
) -> Result<crate::HashSet<u32>, &'static str> {
    match crate::wavemask::ballots_for(code, wave64, reads) {
        Some(value) => crate::decide!(P, evaluation, "emit.append_ballot_uses.pass", Ok(value)),
        None => crate::decide!(
            P,
            evaluation,
            "emit.append_ballot_uses.fail",
            Err("a ballot read otherwise, or a count of other values")
        ),
    }
}

#[inline(always)]
pub(super) fn append_pair<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    wave64: bool,
    masks: &[u16],
) -> bool {
    let correct_pair = if wave64 {
        masks.len() == 2 && masks[0] % 2 == 0 && masks[1] == masks[0] + 1
    } else {
        masks.len() == 1
    };
    if correct_pair {
        crate::decide!(P, evaluation, "emit.append_pair.pass", true)
    } else {
        crate::decide!(P, evaluation, "emit.append_pair.fail", false)
    }
}

#[inline(always)]
pub(super) fn append_uniform_result<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    code: &[Inst],
    uniformity: &crate::uniform::Uniformity,
    results: &[usize],
) -> bool {
    if !results.is_empty() && results.iter().all(|&j| uniformity.is_uniform(code[j].pc)) {
        crate::decide!(P, evaluation, "emit.append_uniform_result.pass", true)
    } else {
        crate::decide!(P, evaluation, "emit.append_uniform_result.fail", false)
    }
}

#[inline(always)]
pub(super) fn append_exec_copy<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    code: &[Inst],
    endpoints: (usize, usize),
    mov: &str,
    uniformity: &crate::uniform::Uniformity,
    targets: &crate::HashSet<u32>,
) -> bool {
    let (from, to) = endpoints;
    let e = &code[from];
    if e.base_name() == Some(mov)
        && e.sdst() == crate::OP_EXEC_LO
        && e.ssrc0() <= crate::OP_VCC_LO
        && uniformity.is_uniform(e.pc)
        && code[from + 1..=to].iter().all(|p| !targets.contains(&p.pc))
    {
        crate::decide!(P, evaluation, "emit.append_exec_copy.pass", true)
    } else {
        crate::decide!(P, evaluation, "emit.append_exec_copy.fail", false)
    }
}

#[inline(always)]
pub(super) fn append_and_block<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    code: &[Inst],
    from: usize,
    to: usize,
    one_block: impl FnOnce(usize, usize) -> bool,
    writes_exec: impl FnMut(&Inst) -> bool,
) -> bool {
    if one_block(from, to) && !code[from + 1..to].iter().any(writes_exec) {
        crate::decide!(P, evaluation, "emit.append_and_block.pass", true)
    } else {
        crate::decide!(P, evaluation, "emit.append_and_block.fail", false)
    }
}

#[inline(always)]
pub(super) fn append_compare_block<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    code: &[Inst],
    from: usize,
    to: usize,
    one_block: impl FnOnce(usize, usize) -> bool,
    writes_exec: impl FnMut(&Inst) -> bool,
) -> bool {
    if one_block(from, to) && !code[from + 1..to].iter().any(writes_exec) {
        crate::decide!(P, evaluation, "emit.append_compare_block.pass", true)
    } else {
        crate::decide!(P, evaluation, "emit.append_compare_block.fail", false)
    }
}

#[inline(always)]
pub(super) fn append_ballot_block<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    code: &[Inst],
    ballot: usize,
    execs: &[usize],
    one_block: impl Fn(usize, usize) -> bool,
    writes_exec: impl Fn(&Inst) -> bool,
) -> bool {
    if execs.iter().any(|&ie| {
        ballot < ie && one_block(ballot, ie) && !code[ballot + 1..ie].iter().any(&writes_exec)
    }) {
        crate::decide!(P, evaluation, "emit.append_ballot_block.pass", true)
    } else {
        crate::decide!(P, evaluation, "emit.append_ballot_block.fail", false)
    }
}

#[inline(always)]
pub(super) fn append_ballot_uniform<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    uniformity: &crate::uniform::Uniformity,
    pc: u32,
) -> bool {
    if uniformity.is_uniform(pc) {
        crate::decide!(P, evaluation, "emit.append_ballot_uniform.pass", true)
    } else {
        false
    }
}

#[inline(always)]
pub(super) fn append_lane_result<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    code: &[Inst],
    wave64: bool,
    results: &crate::HashSet<u32>,
) -> bool {
    if crate::wavemask::read_by_lanes_only(code, wave64, results) {
        crate::decide!(P, evaluation, "emit.append_lane_result.pass", true)
    } else {
        crate::decide!(P, evaluation, "emit.append_lane_result.fail", false)
    }
}

#[inline(always)]
pub(super) fn fixed_input_refusal(
    code: &[Inst], spec: &Spec, plan: &Plan, emission: &mut impl EmissionHook,
) -> Option<&'static str> {
    if let Some(why) = emission.evaluate("shader.translation.inputs:layout_fixed_unsupported:gds", 0,
        |evaluation| fixed_input_gds(evaluation, code)) {
        return Some(why);
    }
    if let Some(why) = emission.evaluate("shader.translation.inputs:layout_fixed_unsupported:marks", 0,
        |evaluation| fixed_input_marks(evaluation, spec, plan)) {
        return Some(why);
    }
    if let Some(why) = emission.evaluate("shader.translation.inputs:layout_fixed_unsupported:debug", 0,
        |evaluation| fixed_input_debug(evaluation, spec)) {
        return Some(why);
    }
    if cfg!(feature = "loop-watchdog")
        && code.iter().any(|inst| inst.branch_target().is_some_and(|target| target <= inst.pc))
    {
        return Some("watchdog");
    }
    emission.evaluate("shader.translation.inputs:layout_fixed_unsupported:buffer_descriptor", 0,
        |evaluation| fixed_input_buffer_descriptor(evaluation, spec, plan))
}

#[inline(always)]
pub(super) fn fixed_inputs<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, refusal: Option<&'static str>,
) -> Option<&'static str> {
    match refusal {
        None => crate::decide!(P, evaluation, "emit.fixed_inputs.pass", None),
        Some(reason) => crate::decide!(P, evaluation, "emit.fixed_inputs.fail", Some(reason)),
    }
}

#[inline(always)]
fn fixed_input_gds<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, code: &[Inst],
) -> Option<&'static str> {
    if super::preflight::uses_gds(code) {
        crate::decide!(P, evaluation, "translation.input.fixed_gds.fail", Some("gds"))
    } else {
        crate::decide!(P, evaluation, "translation.input.fixed_gds.pass", None)
    }
}

#[inline(always)]
fn fixed_input_marks<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, spec: &Spec, plan: &Plan,
) -> Option<&'static str> {
    if super::preflight::write_marks(spec, plan) {
        crate::decide!(P, evaluation, "translation.input.fixed_marks.fail", Some("marks"))
    } else {
        crate::decide!(P, evaluation, "translation.input.fixed_marks.pass", None)
    }
}

#[inline(always)]
fn fixed_input_debug<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, spec: &Spec,
) -> Option<&'static str> {
    if super::preflight::debug_binding(spec) {
        crate::decide!(P, evaluation, "translation.input.fixed_debug.fail", Some("debug"))
    } else {
        crate::decide!(P, evaluation, "translation.input.fixed_debug.pass", None)
    }
}

#[inline(always)]
fn fixed_input_buffer_descriptor<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, spec: &Spec, plan: &Plan,
) -> Option<&'static str> {
    if super::preflight::requires_buffer_descriptor(spec, plan) {
        crate::decide!(P, evaluation, "translation.input.fixed_buffer_descriptor.fail", Some("buffer_descriptor"))
    } else {
        crate::decide!(P, evaluation, "translation.input.fixed_buffer_descriptor.pass", None)
    }
}

#[inline(always)]
pub(super) fn fixed_binding<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    bindings: &'a [super::Binding],
) -> Option<&'a super::Binding> {
    use super::BindingKind;
    match bindings.iter().find(|binding| {
        matches!(
            binding.kind,
            BindingKind::SgprUniform
                | BindingKind::Buffer(_)
                | BindingKind::Gds
                | BindingKind::Debug
                | BindingKind::Watchdog
                | BindingKind::LodStats
                | BindingKind::Marks
        )
    }) {
        None => crate::decide!(P, evaluation, "emit.fixed_binding.pass", None),
        Some(binding) => Some(binding),
    }
}

#[inline(always)]
pub(super) fn partial_subgroup<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    unproven_identity: bool,
    uses_subgroup: bool,
) -> bool {
    if unproven_identity && uses_subgroup {
        crate::decide!(P, evaluation, "emit.partial_subgroup.fail", false)
    } else {
        crate::decide!(P, evaluation, "emit.partial_subgroup.pass", true)
    }
}

#[inline(always)]
pub(super) fn image_sample_type<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    class: super::NumClass,
    types: &super::Types,
) -> Result<Word, &'static str> {
    let ty = match class {
        super::NumClass::Float => types.f32,
        super::NumClass::Sint => types.i32,
        super::NumClass::Uint => types.u32,
        super::NumClass::Any => return Err("image_number_class_unproved"),
    };
    crate::decide!(P, evaluation, "emit.image_sample_type.pass", Ok(ty))
}

#[inline(always)]
pub(super) fn texel_access<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    plan: &super::fmtplan::FormatPlan,
    index: usize,
) -> Result<(super::NumClass, bool), &'static str> {
    match plan.texel_of(index) {
        Some(access) => crate::decide!(P, evaluation, "emit.texel_access.pass", Ok(access)),
        None => Err("a texel resource without accesses"),
    }
}

#[inline(always)]
pub(super) fn loop_block<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    builder: &rspirv::dr::Builder,
) -> Result<(usize, usize), &'static str> {
    let result = builder
        .selected_function()
        .ok_or("no function")
        .and_then(|function| {
            builder
                .selected_block()
                .map(|block| (function, block))
                .ok_or("no block being emitted")
        });
    match result {
        Ok(block) => crate::decide!(P, evaluation, "emit.loop_block.pass", Ok(block)),
        Err(reason) => Err(reason),
    }
}

#[inline(always)]
pub(super) fn append_attempt<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    result: Result<super::Appends, &'static str>,
) -> Result<super::Appends, &'static str> {
    match result {
        Ok(appends) => crate::decide!(P, evaluation, "emit.append_attempt.pass", Ok(appends)),
        Err(reason) => crate::decide!(P, evaluation, "emit.append_attempt.fail", Err(reason)),
    }
}

#[inline(always)]
pub(super) fn append_fallback<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    reason: Option<&'static str>,
) -> Option<&'static str> {
    match reason {
        None => crate::decide!(P, evaluation, "emit.append_fallback.pass", None),
        Some(reason) => crate::decide!(P, evaluation, "emit.append_fallback.fail", Some(reason)),
    }
}

#[inline(always)]
pub(super) fn wave_fallback<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    reason: Option<&'static str>,
) -> Option<&'static str> {
    match reason {
        None => crate::decide!(P, evaluation, "emit.wave_fallback.pass", None),
        Some(reason) => crate::decide!(P, evaluation, "emit.wave_fallback.fail", Some(reason)),
    }
}

#[inline(always)]
pub(super) fn election_fallback<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    mut elected: Vec<u32>,
) -> Option<Vec<u32>> {
    if elected.is_empty() {
        crate::decide!(P, evaluation, "emit.election_fallback.pass", None)
    } else {
        elected.sort();
        crate::decide!(P, evaluation, "emit.election_fallback.fail", Some(elected))
    }
}

#[inline(always)]
pub(super) fn pops_operand<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    op: u16,
    stage: super::Stage,
    strict: bool,
) -> OperandForm {
    match super::emit::operand_form(op, stage, strict) {
        OperandForm::PopsDenied => OperandForm::PopsDenied,
        form => crate::decide!(P, evaluation, "emit.pops_operand.pass", form),
    }
}

#[inline(always)]
pub(super) fn supported_operand<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    form: OperandForm,
) -> OperandForm {
    match form {
        OperandForm::Unsupported => crate::decide!(
            P,
            evaluation,
            "emit.supported_operand.fail",
            OperandForm::Unsupported
        ),
        form => crate::decide!(P, evaluation, "emit.supported_operand.pass", form),
    }
}

#[inline(always)]
pub(super) fn sopp_branch<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    name: &str,
) -> BranchForm {
    match super::emit::branch_form(name) {
        BranchForm::Unsupported => crate::decide!(
            P,
            evaluation,
            "emit.sopp_branch.fail",
            BranchForm::Unsupported
        ),
        form => crate::decide!(P, evaluation, "emit.sopp_branch.pass", form),
    }
}

#[inline(always)]
pub(super) fn flat_segment<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    encoding: crate::Enc,
) -> bool {
    match encoding {
        crate::Enc::Flat | crate::Enc::Scratch => {
            crate::decide!(P, evaluation, "emit.flat_segment.fail", false)
        }
        _ => crate::decide!(P, evaluation, "emit.flat_segment.pass", true),
    }
}

#[inline(always)]
pub(super) fn wave_mask_env<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    option: Option<&'a str>,
) -> Option<&'a str> {
    match option {
        Some(value) => crate::decide!(P, evaluation, "emit.wave_mask_env.pass", Some(value)),
        None => crate::decide!(P, evaluation, "emit.wave_mask_env.fail", None),
    }
}

#[inline(always)]
pub(super) fn subgroup_wave_env<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    option: Option<&'a str>,
) -> Option<&'a str> {
    match option {
        Some(value) => crate::decide!(P, evaluation, "emit.subgroup_wave_env.pass", Some(value)),
        None => crate::decide!(P, evaluation, "emit.subgroup_wave_env.fail", None),
    }
}

#[inline(always)]
pub(super) fn lockstep_env<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    option: Option<&'a str>,
) -> Option<&'a str> {
    match option {
        Some(value) => crate::decide!(P, evaluation, "emit.lockstep_env.pass", Some(value)),
        None => crate::decide!(P, evaluation, "emit.lockstep_env.fail", None),
    }
}

/// Optional process diagnostics read by the native wave-mode selector.
#[derive(Clone, Copy)]
pub enum HostOption {
    WaveMask,
    SubgroupWave,
    LockstepExclusion,
}

/// Select the native diagnostic option from an already read process value.
/// The provider can use an inherited environment or a held value for the
/// same option. Parsing and the address of zero retain the native fallback.
pub fn host_option<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    option: HostOption,
    value: Option<&str>,
    address: u64,
) -> bool {
    let (selected, default, separators) = match option {
        HostOption::WaveMask => (wave_mask_env(evaluation, value), true, &[','][..]),
        HostOption::SubgroupWave => (subgroup_wave_env(evaluation, value), false, &[',', ';'][..]),
        HostOption::LockstepExclusion => (lockstep_env(evaluation, value), false, &[',', ';'][..]),
    };
    let result = host_address_selected(selected, address, default, separators);
    adopt(evaluation, result)
}

#[inline(always)]
pub(super) fn host_address_selected(
    value: Option<&str>,
    address: u64,
    default: bool,
    separators: &[char],
) -> bool {
    match value {
        None => default,
        Some(value) => value.split(separators).any(|address_text| {
            u64::from_str_radix(address_text.trim().trim_start_matches("0x"), 16)
                .is_ok_and(|candidate| candidate == address && candidate != 0)
        }),
    }
}
