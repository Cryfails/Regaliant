//! WhatIf checks owned by the translator's emission and control-flow code.

use super::{Projection, Site, Verdict, Visit};
use crate::analysis::Plan;
use crate::translate::{
    self, Binding, BindingKind, NumClass, Output, R, SgFrame, Spec, Stage, Types, fmtplan,
};
use crate::{Enc, HashMap, Inst};
use crate::seal::{Evaluation, EvaluationPolicy, Input, Off, On, WitnessBatch};
use crate::translate::waveor::{self, OrRead};
use rspirv::spirv::Word;
use std::sync::OnceLock;

mod shadow;
pub use shadow::{EmissionInputs, emission_inputs, emission_inputs_with_builder};
pub(in crate::translate) const SHADOW_FINISHED: &str = "what_if_private_builder_finished";

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum NativeEmissionMode {
    AssumeProof {
        pass: bool,
        proof: &'static str,
        advisory: bool,
    },
    Encodings {
        actual_pass: bool,
        domain: Projection,
    },
}

/// Legacy report details. Migrated rows use these only as shadow estimates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct NativeEmission(
    NativeEmissionMode,
    [Option<&'static str>; 4],
    NativeDecision,
);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct NativeDecision {
    pub predicate: &'static str,
    pub pass: bool,
    branch: DecisionBranch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum DecisionBranch {
    ProductionPass,
    ProductionFail,
    ShadowPass,
    ShadowFail,
}

impl NativeDecision {
    fn new(predicate: &'static str, pass: bool, shadow: bool) -> Self {
        let branch = match (shadow, pass) {
            (false, true) => DecisionBranch::ProductionPass,
            (false, false) => DecisionBranch::ProductionFail,
            (true, true) => DecisionBranch::ShadowPass,
            (true, false) => DecisionBranch::ShadowFail,
        };
        Self { predicate, pass, branch }
    }

    pub fn is_production(self) -> bool {
        self.production_pass().is_some()
    }

    /// A production branch ID and its independently recorded result must agree.
    pub fn production_pass(self) -> Option<bool> {
        match self.branch {
            DecisionBranch::ProductionPass if self.pass => Some(true),
            DecisionBranch::ProductionFail if !self.pass => Some(false),
            _ => None,
        }
    }
}

impl NativeEmission {
    pub fn mode(self) -> NativeEmissionMode {
        self.0
    }

    pub fn prerequisites(self) -> [Option<&'static str>; 4] {
        self.1
    }

    pub fn decision(self) -> NativeDecision {
        self.2
    }

    fn shadowed(mut self) -> Self {
        self.2 = NativeDecision::new(self.2.predicate, self.2.pass, true);
        self
    }
}

fn shadow_visit(mut row: Visit) -> Visit {
    if let Verdict::NativeEmission(check) = row.verdict {
        row.verdict = Verdict::NativeEmission(check.shadowed());
    }
    row
}

/// Statically select emission instrumentation at the translation entry point.
pub(crate) trait EmissionHook {
    type Seal: EvaluationPolicy;
    const ACTIVE: bool;
    const LOWERING: bool = <Off as EvaluationPolicy>::SEALED_EVALUATION;
    const SHADOW: bool = false;
    const MEMORY_DECISIONS: bool = false;
    const SEALED_DECISIONS: bool = <Off as EvaluationPolicy>::SEALED_EVALUATION;

    fn seal_input(&mut self, _: &'static str, _: Option<u32>) -> Option<Evaluation<'_, On>> {
        None
    }
    fn source_widths(&mut self, inst: &Inst) -> Option<[u16; 3]> {
        crate::vgprs::valu_source_widths(inst)
    }

    fn visit(&mut self, row: Visit);

    fn memory_evaluation(
        &mut self,
        _: &'static str,
        _: super::MemoryPoint,
    ) -> Option<crate::seal::Evaluation<'_, crate::seal::On>> {
        None
    }

    #[inline(always)]
    fn wave_or_reads(&mut self, code: &[Inst]) -> HashMap<u32, OrRead> {
        waveor::or_reads(code)
    }

    #[inline(always)]
    fn wave_or_route(&mut self, reads: &HashMap<u32, OrRead>, pc: u32) -> Option<OrRead> {
        waveor::read_route::<Off>(reads.get(&pc).copied(), &mut Evaluation::off())
    }

    #[inline(always)]
    fn evaluate<T>(
        &mut self, _: &'static str, _: u64,
        decide: impl FnOnce(&mut Evaluation<'_, Self::Seal>) -> T,
    ) -> T {
        let mut batch = <Self::Seal as EvaluationPolicy>::Batch::default();
        let mut evaluation = Evaluation::<Self::Seal>::begin(&mut batch, || unreachable!());
        decide(&mut evaluation)
    }

    #[inline(always)]
    fn evaluate_case<T>(&mut self, row: &'static str, operand: u64, _: impl FnOnce() -> &'static str,
        decide: impl FnOnce(&mut Evaluation<'_, Self::Seal>) -> T,
    ) -> T {
        self.evaluate(row, operand, decide)
    }

    fn skip_instruction(&self, _: u32) -> bool {
        false
    }
    fn instruction_refused(&mut self, _: u32) {}
    fn missing_builder_input(&mut self, _: &'static str) {}
    fn builder_inputs_missing(&self) -> bool {
        false
    }

    #[inline(always)]
    fn prepare_pops(
        &mut self, code: &[Inst], spec: &Spec,
    ) -> R<Option<translate::pops::Region>> {
        translate::pops::prepare(code, spec)
    }

    #[inline(always)]
    fn lod_offset(&mut self, offsets: &crate::HashMap<u32, Word>, instruction_pc: u32, load_pc: u32) -> R<Word> {
        use crate::seal::{Evaluation, Off};
        translate::lodfeed::table_offset_evaluated(&mut Evaluation::<Off>::off(), offsets, instruction_pc, load_pc)
    }

    #[inline(always)]
    fn lod_table_admission(&mut self, resource: &crate::analysis::Resource, _: usize) -> bool {
        use crate::seal::{Evaluation, Off};
        translate::lodfeed::table_admission_evaluated(&mut Evaluation::<Off>::off(), resource)
    }

    #[inline(always)]
    fn mark_ordered<const REPLAY: bool>(
        &mut self, module: &mut rspirv::dr::Module,
        observer: &mut super::pops_checks::Observer<REPLAY, impl FnMut(Visit)>,
    ) -> R<()> {
        translate::pops::mark_ordered_accesses(module, observer)
    }

    #[cfg(test)]
    fn before_body(_: &mut translate::T<'_, Self>) -> R<()>
    where
        Self: Sized,
    {
        Ok(())
    }
}

pub(crate) struct NoEmissionVisits;

impl EmissionHook for NoEmissionVisits {
    type Seal = Off;
    const ACTIVE: bool = false;
    #[inline(always)]
    fn visit(&mut self, _: Visit) {}
}

#[cfg(test)]
#[test]
fn wave_recorder_off_has_no_state_or_input_lookup() {
    const {
        assert!(std::mem::size_of::<NoEmissionVisits>() == 0);
        assert!(std::mem::size_of::<Evaluation<'static, Off>>() == 0);
        assert!(!NoEmissionVisits::ACTIVE && !NoEmissionVisits::LOWERING);
        assert!(!NoEmissionVisits::SEALED_DECISIONS);
    }
    let _ = Evaluation::<Off>::begin(&mut (), || panic!("Off consulted its diagnostic input"));
}

pub(in crate::translate) struct ReportEmission<F>(pub F);

impl<F: FnMut(Visit)> EmissionHook for ReportEmission<F> {
    type Seal = Off;
    const ACTIVE: bool = true;
    fn visit(&mut self, row: Visit) {
        (self.0)(row);
    }
}

pub(in crate::translate) struct ReportLowering<F>(pub F);

impl<F: FnMut(Visit)> EmissionHook for ReportLowering<F> {
    type Seal = Off;
    const ACTIVE: bool = false;
    const LOWERING: bool = <On as EvaluationPolicy>::SEALED_EVALUATION;

    fn visit(&mut self, row: Visit) {
        (self.0)(row);
    }
}

pub(in crate::translate) struct SealedLowering<'a, F, R, W, V> {
    pub batch: &'a mut WitnessBatch,
    pub provide: F,
    pub related: R,
    pub wave_inputs: W,
    pub prepared_reads: Option<waveor::PreparedReads>,
    pub visit: V,
}

impl<F, Related, W, V> EmissionHook for SealedLowering<'_, F, Related, W, V>
where
    F: FnMut(&'static str, Option<u32>) -> Option<Input>,
    Related: FnMut(&Input) -> Vec<Input>,
    W: FnMut(u32) -> Vec<(&'static str, Input)>,
    V: FnMut(Visit),
{
    type Seal = On;
    const ACTIVE: bool = false;
    const LOWERING: bool = <On as EvaluationPolicy>::SEALED_EVALUATION;
    const SEALED_DECISIONS: bool = <On as EvaluationPolicy>::SEALED_EVALUATION;

    fn visit(&mut self, row: Visit) {
        (self.visit)(row);
    }

    fn wave_or_reads(&mut self, code: &[Inst]) -> HashMap<u32, OrRead> {
        self.prepared_reads = waveor::PreparedReads::new(code);
        HashMap::default()
    }

    fn wave_or_route(&mut self, _: &HashMap<u32, OrRead>, pc: u32) -> Option<OrRead> {
        let prepared = self.prepared_reads.as_ref().filter(|prepared| prepared.has(pc))?;
        let inputs = (self.wave_inputs)(pc);
        if inputs.is_empty() {
            prepared.read(pc, &mut Evaluation::off())
        } else {
            let mut evaluation = Evaluation::begin_routed(self.batch, inputs);
            prepared.read(pc, &mut evaluation)
        }
    }

    fn evaluate<T>(
        &mut self, check: &'static str, operand: u64,
        decide: impl FnOnce(&mut Evaluation<'_, On>) -> T,
    ) -> T {
        let input = (self.provide)(check, u32::try_from(operand).ok());
        translate::emission_seal::evaluate_input(self.batch, input, &mut self.related, decide)
    }

    fn seal_input(&mut self, check: &'static str, pc: Option<u32>) -> Option<Evaluation<'_, On>> {
        let input = (self.provide)(check, pc)?;
        assert_eq!(input.row.check, check, "lowering input selected for a different check");
        Some(Evaluation::begin(self.batch, || input))
    }
}

/// A replay operand provider opens one evaluation for one prepared lane read.
pub(in crate::translate) struct WaveReduction<'eval, 'batch> {
    pub(in crate::translate) pc: u32,
    pub(in crate::translate) evaluation: Option<&'eval mut Evaluation<'batch, On>>,
}

impl EmissionHook for WaveReduction<'_, '_> {
    type Seal = Off;
    const ACTIVE: bool = false;
    fn visit(&mut self, _: Visit) {}

    fn wave_or_reads(&mut self, code: &[Inst]) -> HashMap<u32, OrRead> {
        match self.evaluation.as_deref_mut() {
            Some(evaluation) => waveor::sealed_or_reads(code, self.pc, evaluation),
            None => waveor::or_reads(code),
        }
    }

    fn wave_or_route(&mut self, reads: &HashMap<u32, OrRead>, pc: u32) -> Option<OrRead> {
        if pc == self.pc && let Some(evaluation) = self.evaluation.take() {
            waveor::read_route::<On>(reads.get(&pc).copied(), evaluation)
        } else {
            waveor::read_route::<Off>(reads.get(&pc).copied(), &mut Evaluation::off())
        }
    }
}

pub(in crate::translate) struct Proof {
    site: Site,
    assumption: &'static str,
    advisory: bool,
}

impl Proof {
    #[inline(always)]
    pub(in crate::translate) fn native_option<T, H: EmissionHook>(
        &'static self, operand: u32, hook: &mut H, pass_on_none: bool,
        decide: impl FnOnce(&mut Evaluation<'_, H::Seal>) -> Option<T>,
    ) -> Option<T> {
        let result = hook.evaluate(self.site.id, u64::from(operand), decide);
        if H::ACTIVE {
            self.decision(operand, result.is_none() == pass_on_none, hook);
        }
        result
    }

    #[inline(always)]
    pub(in crate::translate) fn native_continue<H: EmissionHook>(
        &'static self, operand: u32, first_error: &mut Option<&'static str>, hook: &mut H,
        decide: impl FnOnce(&mut Evaluation<'_, H::Seal>) -> bool,
    ) -> Result<(), &'static str> {
        if !self.native_guard(operand, hook, decide) {
            if !H::ACTIVE {
                return Err(self.site.refusal);
            }
            first_error.get_or_insert(self.site.refusal);
        }
        Ok(())
    }

    #[inline(always)]
    pub(in crate::translate) fn native_result<T, H: EmissionHook>(
        &'static self, operand: u32, hook: &mut H,
        decide: impl FnOnce(&mut Evaluation<'_, H::Seal>) -> Result<T, &'static str>,
    ) -> Result<T, &'static str> {
        let result = hook.evaluate(self.site.id, u64::from(operand), decide);
        if H::ACTIVE {
            self.decision(operand, result.is_ok(), hook);
        }
        result
    }

    #[inline(always)]
    pub(in crate::translate) fn native_guard<H: EmissionHook>(
        &'static self, operand: u32, hook: &mut H,
        decide: impl FnOnce(&mut Evaluation<'_, H::Seal>) -> bool,
    ) -> bool {
        let pass = hook.evaluate(self.site.id, u64::from(operand), decide);
        if H::ACTIVE {
            self.decision(operand, pass, hook);
        }
        pass
    }

    #[inline(always)]
    pub(in crate::translate) fn native_guard_case<H: EmissionHook>(
        &'static self, operand: u32, hook: &mut H, class: impl FnOnce() -> &'static str,
        decide: impl FnOnce(&mut Evaluation<'_, H::Seal>) -> bool,
    ) -> bool {
        let pass = hook.evaluate_case(self.site.id, u64::from(operand), class, decide);
        if H::ACTIVE {
            self.decision(operand, pass, hook);
        }
        pass
    }

    #[inline(always)]
    pub(in crate::translate) fn continue_proof<H: EmissionHook>(
        &'static self,
        operand: u32,
        pass: bool,
        first_error: &mut Option<&'static str>,
        hook: &mut H,
    ) -> Result<(), &'static str> {
        if !self.accepts(operand, pass, hook) {
            if !H::ACTIVE {
                return Err(self.site.refusal);
            }
            first_error.get_or_insert(self.site.refusal);
        }
        Ok(())
    }

    #[inline(always)]
    pub(in crate::translate) fn accepts<H: EmissionHook>(
        &'static self,
        operand: u32,
        pass: bool,
        hook: &mut H,
    ) -> bool {
        if H::ACTIVE {
            let _ = self.require(operand, pass.then_some(()), hook);
        }
        pass
    }

    #[inline(always)]
    pub(in crate::translate) fn get<T, H: EmissionHook>(
        &'static self,
        operand: u32,
        value: Option<T>,
        hook: &mut H,
    ) -> Result<T, &'static str> {
        if H::ACTIVE {
            self.require(operand, value, hook)
        } else {
            value.ok_or(self.site.refusal)
        }
    }

    /// The strict instantiation supplies an empty callback. It takes the same
    /// value or named error and needs no report state or runtime mode test.
    #[inline(always)]
    fn require<T>(
        &'static self,
        operand: u32,
        value: Option<T>,
        hook: &mut impl EmissionHook,
    ) -> Result<T, &'static str> {
        match value {
            Some(value) => {
                self.decision(operand, true, hook);
                Ok(value)
            }
            None => {
                self.decision(operand, false, hook);
                Err(self.site.refusal)
            }
        }
    }

    fn decision<H: EmissionHook>(&'static self, operand: u32, pass: bool, hook: &mut H) {
        hook.visit(Visit {
            site: &self.site,
            operand: Some(u64::from(operand)),
            verdict: Verdict::NativeEmission(NativeEmission(
                NativeEmissionMode::AssumeProof {
                    pass,
                    proof: self.assumption,
                    advisory: self.advisory,
                },
                [None; 4],
                NativeDecision::new(self.site.id, pass, true),
            )),
        });
    }
}

#[inline]
pub(in crate::translate) fn batch_input_ok(spec: &Spec) -> bool {
    !spec
        .ps_inputs
        .iter()
        .any(|i| i.constant().is_none() && u32::from(i.param) == translate::BATCH_VARYING)
}

#[inline]
pub(in crate::translate) fn early_depth_ok(spec: &Spec, exports: bool) -> bool {
    spec.tests_declare == translate::TestsDeclare::Nothing || !exports
}

macro_rules! proof {
    ($name:ident, $id:literal, $refusal:literal, $source:expr, $assumption:literal) => {
        proof!($name, $id, $refusal, $source, $assumption, false);
    };
    ($name:ident, $id:literal, $refusal:literal, $source:expr, $assumption:literal, $advisory:literal) => {
        pub(in crate::translate) const $name: &Proof = &Proof {
            site: Site {
                id: $id,
                refusal: $refusal,
                source: $source,
                stand_in: "P",
            },
            assumption: $assumption,
            advisory: $advisory,
        };
    };
}

const EXEC: &str = "AMD RDNA2 ISA §§3.3, 3.8, 5.2, 12.8; subgroup_appends dataflow proof";
const MEMORY: &str = "AMD RDNA2 ISA §§8.1.4, 8.3, 12.8; subgroup_appends dataflow proof";
const STAGE: &str = "AMD RDNA2 ISA §§4.3, 5.2; subgroup_appends compute-only lowering";
const LABEL: &str = "SPIR-V 1.3 OpFunction, OpLabel and OpPhi; translator block selection";
const SGPR: &str =
    "AMD RDNA2 ISA §§3.2, 4.3; SPIR-V 1.3 OpAccessChain and OpLoad; translator SGPR layout";
const SAMPLER: &str =
    "AMD RDNA2 ISA §8.2.7 Table 46 and §13.7.1 MIMG SSAMP; translator resource plan";
const WAVE: &str = "AMD RDNA2 ISA §§2.3, 3.3, 12.8; SPIR-V subgroup ballot, vote and shuffle";
const LDS: &str = "AMD RDNA2 ISA §§8.3, 9; Vulkan Compute Shaders and workgroup scope";
const POPS: &str = "AMD RDNA2 ISA §5.8; SPV_EXT_fragment_shader_interlock";
const IMAGE: &str =
    "AMD RDNA2 ISA §8.2.6 Table 45; SPIR-V 1.3 OpTypeImage; translator image specialization";
const TABLE: &str = "AMD RDNA2 ISA §§7.1, 8.2.6; translator Plan table-load origin";
const FIXED: &str =
    "Vulkan Pipeline Layouts and Push Constants; translator fixed descriptor layout";
const BRANCH: &str = "AMD RDNA2 ISA §§5.2, 5.3, 12.5, 13.1.5 SOPP";
const HOST: &str = "Native translator diagnostic option and its parser in translate/mod.rs";

proof!(
    LABEL_BLOCK,
    "site.14a5be9f4332.1",
    "no block being emitted",
    LABEL,
    "the predecessor block can be looked up"
);
proof!(
    LABEL_ID,
    "site.ec42f3517a7a.1",
    "a block without its label",
    LABEL,
    "the selected predecessor block exists"
);
proof!(
    LEADER_WRITE,
    "site.c79d4c9af33d.1",
    "append leader without its variable",
    WAVE,
    "subgroup append lowering selected an election"
);
proof!(
    LEADER_READ,
    "site.23ac9c33d9ab.1",
    "append result read without a leader",
    WAVE,
    "subgroup append lowering selected a result read"
);
proof!(
    WARN_UNIQUE,
    "site.804215bf8a56.1",
    "duplicate_translation_warning",
    "Translator T::warnings deduplication",
    "a translator warning is available",
    true
);
proof!(
    SGPR_LOAD_BLOCK,
    "site.e16d988cc1e6.1",
    "no block being emitted",
    SGPR,
    "a batched SGPR read is to be hoisted in this function"
);
proof!(
    SGPR_HOIST_TABLE,
    "site.ea4871286e94.1",
    "no SGPR read table",
    SGPR,
    "a new batched SGPR read was emitted"
);
proof!(
    SGPR_ENTRY_BLOCK,
    "site.d05762300fc3.1",
    "the entry block of the program",
    SGPR,
    "hoisted reads have an owning function"
);
proof!(
    SGPR_ENTRY_OFFSET,
    "site.27a2bea7fa91.1",
    "the instruction that makes the command's offset",
    SGPR,
    "the hoist's entry block is available"
);
proof!(
    SGPR_UNIFORM,
    "site.9bdb100cbd34.1",
    "no uniform buffer",
    SGPR,
    "the batched read selects the uniform-buffer path"
);
proof!(
    SGPR_SPLIT_OFFSET,
    "site.a7a6144d29d8.1",
    "SGPR data read before its offset was loaded",
    SGPR,
    "the batched read has a uniform buffer"
);
proof!(
    SGPR_INDEX_OFFSET,
    "site.34ade8ff6895.1",
    "SGPR data read before its offset was loaded",
    SGPR,
    "the resource read uses a command-relative offset"
);
proof!(
    SAMPLER_FIXED,
    "site.787f99d8ccae.1",
    "resource_not_sampler",
    SAMPLER,
    "the bindless sampler ID resolves to a plan entry"
);
proof!(
    SAMPLER_PUSH,
    "site.32c7d3640f35.1",
    "resource_not_sampler",
    SAMPLER,
    "the pushed sampler ID resolves to a plan entry"
);
proof!(
    LANE_EXCHANGE,
    "site.a5b0ba88b157.1",
    "divergent_lane_exchange",
    WAVE,
    "a compute lane exchange is reached"
);
proof!(
    FIRST_LANE,
    "site.bdceebbb53a9.1",
    "first_lane_requires_wave",
    WAVE,
    "a first-lane read needs values from both halves of its wave"
);
proof!(
    LDS_ORDER,
    "site.d0bee9a319ca.1",
    "divergent_lds_order",
    LDS,
    "a compute LDS instruction requires lane ordering"
);
proof!(
    WAVE_BALLOT,
    "site.dd548cc65591.1",
    "wave ballot outside lockstep mode",
    WAVE,
    "the emitter chose the workgroup ballot"
);
proof!(
    WAVE_ANY,
    "site.ef6e9a50f427.1",
    "vote outside lockstep mode",
    WAVE,
    "the emitter chose the workgroup vote"
);
proof!(
    LOOP_BLOCK,
    "site.116b900505a6.1",
    "no selected loop function or block",
    LABEL,
    "the counted loop has a predecessor"
);
proof!(
    LOOP_LABEL,
    "site.41a6ca77950e.1",
    "the block being emitted has no label",
    LABEL,
    "the counted loop's predecessor block exists"
);
proof!(
    POPS_STRUCTURED,
    "site.27ab8de13022.1",
    "pops_wait_sequence_unmatched",
    POPS,
    "the program has a matched POPS region"
);
proof!(
    RESOLVED_RESOURCE,
    "site.552e444f6206.1",
    "translation_gpu_resolved_resource",
    "AMD RDNA2 ISA §§7.1, 8.1; translator Spec::gpu_res",
    "the instruction's resolved resource is identified"
);
proof!(
    POPS_ORDER,
    "site.dd1d8de148e6.1",
    "pops_wait_sequence_unmatched",
    POPS,
    "POPS prepare identified the protocol region"
);
proof!(
    POPS_MEMORY,
    "site.1433541d80c2.1",
    "pops_memory_visibility_unoffered",
    "Vulkan VK_KHR_vulkan_memory_model; SPV_KHR_vulkan_memory_model",
    "the POPS region's memory effects are available"
);
proof!(
    RING_BATCHED,
    "site.634f1f72f5be.1",
    "translation_ring_batched",
    FIXED,
    "the selected binding layout's ring writes are known"
);
proof!(
    FIXED_BATCHED,
    "site.23647b584865.1",
    "layout_fixed_unsupported:batched",
    FIXED,
    "the translator's binding and batch form are known"
);
proof!(
    APPEND_ATTEMPT,
    "site.77b9b8afb3de.1",
    "subgroup_append_proof_refused",
    MEMORY,
    "the emitter requested subgroup append lowering",
    true
);
proof!(
    CYL_WRAP,
    "site.546915d43042.1",
    "cyl_wrap_unoffered",
    "Mesa gfx103 SPI_PS_INPUT_CNTL.CYL_WRAP; Vulkan VK_KHR_fragment_shader_barycentric",
    "the translated fragment's wrap channels and offer are available"
);
proof!(
    APPEND_FALLBACK,
    "site.91789081d7a7.1",
    "subgroup_append_lowering_left_out",
    MEMORY,
    "the translator selected the append route"
);
proof!(
    SG_WAVE_FALLBACK,
    "site.4e27f0a68bae.1",
    "subgroup_wave_lowering_left_out",
    WAVE,
    "the translator selected the wave route"
);
proof!(
    ELECTION_FALLBACK,
    "site.415b4df1ac69.1",
    "per_lane_atomic_append",
    MEMORY,
    "the emitter has finished lane-0 election analysis"
);
proof!(
    FIXED_INPUTS,
    "site.6f092e4bc291.1",
    "layout_fixed_unsupported",
    FIXED,
    "the fixed descriptor form was requested"
);
proof!(
    IMAGE_CLASS,
    "site.138671b9a755.1",
    "image_class_agnostic_refused",
    IMAGE,
    "the image has a specialized view and known uses"
);
proof!(
    IMAGE_EMIT_CLASS,
    "site.163f7da8ba85.1",
    "image_number_class_unproved",
    IMAGE,
    "lowering expanded the source image class into concrete SPIR-V types"
);
proof!(
    TABLE_DIMENSION,
    "site.6f896665b435.1",
    "image_table_dynamic_dimension_refused",
    IMAGE,
    "the image table has a bindless specialization"
);
proof!(
    TABLE_LOAD_FIXED,
    "site.1cf622f1172a.1",
    "image table without its load",
    TABLE,
    "the image table has a bindless declaration"
);
proof!(
    TABLE_LOAD_PUSH,
    "site.1cf622f1172a.2",
    "image table without its load",
    TABLE,
    "the image table has a pushed declaration"
);
proof!(
    TEXEL_OFFSET,
    "site.97a4e4c01101.1",
    "texel_offset_not_element",
    "AMD RDNA2 ISA §8.1; Vulkan Storage Texel Buffer coordinates",
    "the formatted buffer access plan is available"
);
proof!(
    VERTEX_LIMIT,
    "site.25ffe33735fe.1",
    "vertex_input_over_limit",
    "Vulkan VkPhysicalDeviceLimits::maxVertexInputAttributes; translator vertex format plan",
    "vertex access locations have been calculated"
);
proof!(
    TEXEL_ACCESS,
    "site.6655f9bcd4ff.1",
    "a texel resource without accesses",
    "AMD RDNA2 ISA §8.1; translator formatted-access plan",
    "the emitter is declaring a typed texel resource"
);
proof!(
    SGPR_HOIST_FUNCTION,
    "site.965217e251bc.1",
    "no function",
    LABEL,
    "the batched entry prologue established its SGPR data offset"
);
proof!(
    BATCH_INPUT,
    "site.e0dcaceaff6b.1",
    "batch_varying_in_use",
    "Mesa gfx103 SPI_PS_INPUT_CNTL_0 OFFSET; Vulkan Shader Interfaces Location Assignment",
    "the batched fragment has a complete input layout"
);
proof!(
    EARLY_DEPTH,
    "site.e9b566ac590f.1",
    "tests_declare_with_depth_export",
    "Vulkan Fragment Operations: Early Fragment Tests and Depth Replacement; AMD RDNA2 ISA §13.9 EXP",
    "the fragment export and execution mode are available"
);
proof!(
    PARTIAL_SUBGROUP,
    "site.330c94f16ee1.1",
    "partial_subgroup_invocation_identity_unproved",
    "Vulkan Subgroup Operations: SubgroupLocalInvocationId; translator subgroup padding",
    "the compute group and emitted subgroup operations are available"
);
proof!(
    FIXED_BINDINGS,
    "site.5b6bf41f51eb.1",
    "layout_fixed_unsupported:emitted_binding",
    FIXED,
    "the fixed layout has finished declaring module bindings"
);
proof!(
    MASK_ENV,
    "site.399a3252f471.1",
    "wave_masks_default_selected",
    HOST,
    "the wave-mask option was read",
    true
);
proof!(
    SG_WAVE_ENV,
    "site.d0f52e53ff19.1",
    "subgroup_waves_default_selected",
    HOST,
    "the subgroup-wave option was read",
    true
);
proof!(
    LOCKSTEP_ENV,
    "site.eb88492a4681.1",
    "lockstep_default_selected",
    HOST,
    "the lockstep exclusion option was read",
    true
);
proof!(
    SCC_DEFINITION,
    "site.04b3ae93e65a.1",
    "lane_dependent_scc_definition_outside_block",
    BRANCH,
    "the divergent SCC branch and its block prefix are available"
);

proof!(
    APPEND_STAGE,
    "site.bd3c660a80d8.1",
    "not a compute program",
    STAGE,
    "append program and stage are available",
    true
);
proof!(
    APPEND_PAIR,
    "site.bd9cee770691.1",
    "a count of other than the ballot's two halves",
    EXEC,
    "the atomic increment has identifiable ballot reads",
    true
);
proof!(
    APPEND_UNIFORM_RESULT,
    "site.2d9b8e54a056.1",
    "its result not read back in a uniform block",
    MEMORY,
    "the atomic result has identifiable uses",
    true
);
proof!(
    APPEND_EXEC_WRITE,
    "site.0885ea7d16f5.1",
    "no EXEC write before the atomic",
    EXEC,
    "the atomic and its preceding instructions are available",
    true
);
proof!(
    APPEND_EXEC_COPY,
    "site.65d79615bbf7.1",
    "the atomic's EXEC not a uniform copy reaching it alone",
    EXEC,
    "the atomic has a preceding EXEC definition",
    true
);
proof!(
    APPEND_ELECTION_WRITE,
    "site.5a05b9263c54.1",
    "no election before the atomic's EXEC",
    EXEC,
    "the EXEC copy has an identifiable SGPR source",
    true
);
proof!(
    APPEND_AND_BLOCK,
    "site.24db3122365a.1",
    "the election apart from the atomic's EXEC",
    EXEC,
    "an EXEC-and-one election defines the copied SGPR",
    true
);
proof!(
    APPEND_ELECTION_FORM,
    "site.b2f4b4330d82.1",
    "an election of another form",
    EXEC,
    "the candidate election defines the copied SGPR",
    true
);
proof!(
    APPEND_COMPARE_BLOCK,
    "site.24db3122365a.2",
    "the election apart from the atomic's EXEC",
    EXEC,
    "a lane-index comparison defines the copied SGPR",
    true
);
proof!(
    APPEND_PRESENT,
    "site.146d0c456411.1",
    "no append",
    MEMORY,
    "the instruction stream is available",
    true
);
proof!(
    APPEND_BALLOT_USES,
    "site.f953fbea386e.1",
    "a ballot read otherwise, or a count of other values",
    EXEC,
    "all candidate append count and rank inputs are available",
    true
);
proof!(
    APPEND_BALLOT_BLOCK,
    "site.6da273d0283d.1",
    "a ballot apart from its atomic's EXEC",
    EXEC,
    "the append has an identified ballot and EXEC definition",
    true
);
proof!(
    APPEND_BALLOT_UNIFORM,
    "site.06851102ce79.1",
    "a ballot in a divergent block",
    EXEC,
    "the ballot and EXEC definition are in one block",
    true
);
proof!(
    APPEND_LANE_RESULT,
    "site.2b151dd32114.1",
    "a result read by scalar code",
    MEMORY,
    "the subgroup append has identified result consumers",
    true
);

#[inline]
pub(in crate::translate) fn fixed_inputs(
    code: &[Inst],
    spec: &Spec,
    plan: &Plan,
    hook: &mut impl EmissionHook,
) -> Option<&'static str> {
    let refusal = translate::emission_seal::fixed_input_refusal(code, spec, plan, hook);
    FIXED_INPUTS.native_option(0, hook, true, |evaluation| {
        translate::emission_seal::fixed_inputs(evaluation, refusal)
    })
}

#[inline]
pub(in crate::translate) fn fixed_binding<'a>(
    bindings: &'a [Binding],
    hook: &mut impl EmissionHook,
) -> Option<&'a Binding> {
    FIXED_BINDINGS.native_option(0, hook, true, |evaluation| {
        translate::emission_seal::fixed_binding(evaluation, bindings)
    })
}

/// An omitted declaration can only add binding kinds to the builder's list.
/// The native rule rejects on existence of a forbidden kind. Therefore the
/// unchanged list and that list with one forbidden kind cover all additions.
pub(in crate::translate) fn shadow_fixed_bindings(
    bindings: &[Binding],
    hook: &mut impl EmissionHook,
) {
    if !hook.builder_inputs_missing() {
        fixed_binding(bindings, hook);
        return;
    }
    let rejected = fixed_binding(bindings, &mut NoEmissionVisits).is_some();
    if rejected {
        fixed_binding(bindings, hook);
        return;
    }
    let mut passed = ReportEmission(|row| {
        hook.visit(shadow::conditional(
            row,
            "omitted declarations add no forbidden binding kind (fixed_binding)",
        ));
    });
    fixed_binding(bindings, &mut passed);
    let mut failed = ReportEmission(|row| {
        hook.visit(shadow::conditional(
            row,
            "at least one omitted declaration adds a forbidden binding kind (fixed_binding)",
        ));
    });
    let mut with_forbidden = bindings.to_vec();
    with_forbidden.push(Binding {
        binding: 0,
        kind: BindingKind::SgprUniform,
    });
    fixed_binding(&with_forbidden, &mut failed);
}

#[inline(always)]
pub(in crate::translate) fn partial_subgroup(
    unproven_identity: bool,
    uses_subgroup: bool,
    hook: &mut impl EmissionHook,
) -> bool {
    !PARTIAL_SUBGROUP.native_guard(0, hook, |evaluation| {
        translate::emission_seal::partial_subgroup(evaluation, unproven_identity, uses_subgroup)
    })
}

pub(in crate::translate) fn shadow_partial_subgroup(
    unproven_identity: bool,
    uses_subgroup: bool,
    hook: &mut impl EmissionHook,
) {
    if !hook.builder_inputs_missing() || !unproven_identity || uses_subgroup {
        partial_subgroup(unproven_identity, uses_subgroup, hook);
        return;
    }
    // T::uses_subgroup_ops is an existence test. The omitted instructions
    // either add a GroupNonUniform capability or add none.
    for (uses_subgroup, premise) in [
        (
            false,
            "omitted instructions add no GroupNonUniform capability (T::uses_subgroup_ops)",
        ),
        (
            true,
            "an omitted instruction adds a GroupNonUniform capability (T::uses_subgroup_ops)",
        ),
    ] {
        partial_subgroup(
            unproven_identity,
            uses_subgroup,
            &mut ReportEmission(|row| {
                hook.visit(shadow::conditional(row, premise));
            }),
        );
    }
}

#[inline]
pub(in crate::translate) fn image_sample_type(
    class: NumClass,
    types: &Types,
    index: usize,
    hook: &mut impl EmissionHook,
) -> R<u32> {
    IMAGE_EMIT_CLASS
        .native_result(index as u32, hook, |evaluation| {
            translate::emission_seal::image_sample_type(evaluation, class, types)
        })
        .map_err(|_| format!("image resource {index}: no number class"))
}

#[inline]
pub(in crate::translate) fn texel_access(
    plan: &fmtplan::FormatPlan,
    index: usize,
    hook: &mut impl EmissionHook,
) -> R<(NumClass, bool)> {
    Ok(TEXEL_ACCESS.native_result(index as u32, hook, |evaluation| {
        translate::emission_seal::texel_access(evaluation, plan, index)
    })?)
}

#[inline]
pub(in crate::translate) fn host_selection<H: EmissionHook>(
    check: &'static Proof,
    addr: u64,
    value: Option<&str>,
    default: bool,
    separators: &[char],
    hook: &mut H,
) -> bool {
    let selected = if H::Seal::SEALED_EVALUATION {
        use translate::emission_seal;
        match check.site.id {
            "site.399a3252f471.1" => check.native_option(0, hook, false, |evaluation| {
                emission_seal::wave_mask_env(evaluation, value)
            }),
            "site.d0f52e53ff19.1" => check.native_option(0, hook, false, |evaluation| {
                emission_seal::subgroup_wave_env(evaluation, value)
            }),
            "site.eb88492a4681.1" => check.native_option(0, hook, false, |evaluation| {
                emission_seal::lockstep_env(evaluation, value)
            }),
            _ => unreachable!(),
        }
    } else {
        check.get(0, value, hook).ok()
    };
    translate::emission_seal::host_address_selected(selected, addr, default, separators)
}

struct Field {
    site: Site,
}

impl Field {
    #[inline]
    fn check<H: EmissionHook>(
        &'static self,
        value: u32,
        pass: bool,
        domain: impl FnOnce() -> Projection,
        hook: &mut H,
    ) -> Result<(), &'static str> {
        if H::ACTIVE {
            self.report(value, pass, domain(), hook);
        }
        pass.then_some(()).ok_or(self.site.refusal)
    }

    fn report<H: EmissionHook>(
        &'static self,
        operand: u32,
        pass: bool,
        domain: Projection,
        hook: &mut H,
    ) {
        hook.visit(Visit {
            site: &self.site,
            operand: Some(u64::from(operand)),
            verdict: Verdict::NativeEmission(NativeEmission(
                NativeEmissionMode::Encodings {
                    actual_pass: pass,
                    domain,
                },
                [None; 4],
                NativeDecision::new(self.site.id, pass, H::SHADOW || self.site.id.starts_with("site.")),
            )),
        });
    }
}

macro_rules! field {
    ($name:ident, $id:literal, $refusal:expr, $source:expr) => {
        const $name: &Field = &Field {
            site: Site {
                id: $id,
                refusal: $refusal,
                source: $source,
                stand_in: "V",
            },
        };
    };
}

field!(
    POPS_OPERAND,
    "site.bfb9aeed85fc.1",
    "translation_pops_exiting_operand",
    "AMD RDNA2 ISA §§5.8, 6.2 and §13 scalar source encoding 239"
);
field!(
    UNSUPPORTED_OPERAND,
    "site.fdfa812f0e18.1",
    "unsupported_operand_encoding",
    "AMD RDNA2 ISA §§6.2, 13 instruction source encodings"
);
field!(
    RESERVED_OPERAND,
    "rdna.emission.source.reserved",
    "translation_operand_encoding_reserved",
    "AMD RDNA2 ISA §5.2 Table 10 and §6.2 Table 20, scalar and vector source encodings"
);
field!(
    SOPP_BRANCH,
    "site.3ce50eaa67ce.1",
    "unsupported_sopp_branch",
    BRANCH
);
field!(
    FLAT_SEGMENT,
    "site.b96d22d31596.1",
    "translation_flat_scratch_unsupported",
    "AMD RDNA2 ISA §13.8.1 Table 102 FLAT SEG"
);
field!(
    FLAT_RESERVED,
    "rdna.emission.flat.reserved_segment",
    crate::FLAT_SEGMENT_RESERVED,
    "AMD RDNA2 ISA §9.1 Table 51 and §13.8.1 Table 102 FLAT SEG"
);
field!(
    VINTRP_OP,
    "rdna.emission.vintrp.op",
    "translation_vintrp_opcode_reserved",
    "AMD RDNA2 ISA §10.4.2 Table 53 and §13.4.1 Table 93 VINTRP OP"
);
field!(
    VINTRP_ATTR,
    "rdna.emission.vintrp.attr",
    "translation_vintrp_attribute_undefined",
    "AMD RDNA2 ISA §10.4.2 Table 53 and §13.4.1 Table 93 VINTRP ATTR"
);
field!(
    VINTRP_MOV_SRC,
    "rdna.emission.vintrp.mov_source",
    "translation_vintrp_mov_selector_reserved",
    "AMD RDNA2 ISA §10.4.2 Table 53 VINTRP MOV VSRC[1:0]"
);
field!(
    ATOMIC_DMASK,
    "rdna.emission.mimg.atomic_dmask",
    "translation_image_atomic_dmask_reserved",
    "AMD RDNA2 ISA §8.2 MIMG atomic DMASK, and §12.16 MIMG opcodes"
);
field!(
    ATOMIC_WIDTH,
    "rdna.emission.mimg.atomic_width",
    "translation_image_atomic_64bit_unsupported",
    "AMD RDNA2 ISA §8.2 MIMG atomic DMASK; Vulkan SPIR-V Image Format requirements"
);
field!(
    GATHER_DMASK,
    "rdna.emission.mimg.gather_dmask",
    "translation_image_gather_dmask_undefined",
    "AMD RDNA2 ISA §§8.2, 12.16; AMD ROCm AMDGPU modifier syntax, dmask; LLVM validateMIMGGatherDMask"
);
field!(
    EXP_TARGET,
    "rdna.emission.exp.target",
    "export_target_undefined",
    "AMD RDNA2 ISA §11.1 Table 56 and §13.9 Table 106 EXP TARGET"
);
field!(
    EXP_COMPRESSED_EN,
    "rdna.emission.exp.compressed_en",
    "export_compressed_enable_reserved",
    "AMD RDNA2 ISA §13.9 Table 106 EXP COMPR=1 EN"
);
field!(
    EXP_EMPTY_EN,
    "rdna.emission.exp.empty_en",
    "export_enable_empty_non_null",
    "AMD RDNA2 ISA §13.9 Table 106 EXP EN and NULL pixel shader export (EN=0 writes no channel); the same no-write meaning for MRT0-7 and MRTZ, rule export_enable_empty_color_no_write (best evidence, owner G391: the game's own pixel programs emit it, LLVM AMDGPU gfx10 disassembler accepts it); POS, PRIM and PARAM stay refused"
);
field!(
    SDWA_DST_SEL,
    "rdna.emission.sdwa.dst_sel",
    "translation_sdwa_dst_sel_reserved",
    "AMD RDNA2 ISA §13.3.7 Table 88 SDWA DST_SEL"
);
field!(
    SDWA_DST_U,
    "rdna.emission.sdwa.dst_u",
    "translation_sdwa_dst_unused_reserved",
    "AMD RDNA2 ISA §13.3.7 Table 88 SDWA DST_U"
);
field!(
    SDWA_SRC0_SEL,
    "rdna.emission.sdwa.src0_sel",
    "translation_sdwa_src0_sel_reserved",
    "AMD RDNA2 ISA §13.3.7 Table 88 and §13.3.8 Table 89 SDWA/SDWAB SRC0_SEL"
);
field!(
    SDWA_SRC1_SEL,
    "rdna.emission.sdwa.src1_sel",
    "translation_sdwa_src1_sel_reserved",
    "AMD RDNA2 ISA §13.3.7 Table 88 and §13.3.8 Table 89 SDWA/SDWAB SRC1_SEL"
);

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::translate) enum OperandForm {
    Sgpr,
    UnsignedInline,
    SignedInline,
    FloatInline(u32),
    PopsDenied,
    PopsLegacy,
    MaskZero,
    Scc,
    Literal,
    Vgpr,
    Unsupported,
}

pub(in crate::translate) fn operand_form(op: u16, stage: Stage, strict: bool) -> OperandForm {
    use OperandForm::*;
    match op {
        0..=127 => Sgpr,
        128..=192 => UnsignedInline,
        193..=208 => SignedInline,
        240 => FloatInline(0.5f32.to_bits()),
        241 => FloatInline((-0.5f32).to_bits()),
        242 => FloatInline(1.0f32.to_bits()),
        243 => FloatInline((-1.0f32).to_bits()),
        244 => FloatInline(2.0f32.to_bits()),
        245 => FloatInline((-2.0f32).to_bits()),
        246 => FloatInline(4.0f32.to_bits()),
        247 => FloatInline((-4.0f32).to_bits()),
        248 => FloatInline(0x3e22_f983),
        crate::OP_POPS_EXITING_WAVE_ID if strict => PopsDenied,
        crate::OP_POPS_EXITING_WAVE_ID if stage == Stage::Fragment => PopsLegacy,
        crate::OP_VCCZ | crate::OP_EXECZ => MaskZero,
        crate::OP_SCC => Scc,
        crate::OP_LITERAL => Literal,
        256..=511 => Vgpr,
        _ => Unsupported,
    }
}

#[inline]
pub(in crate::translate) fn operand<H: EmissionHook>(
    ins: &Inst,
    op: u16,
    stage: Stage,
    strict: bool,
    hook: &mut H,
) -> OperandForm {
    let form = hook.evaluate_case(POPS_OPERAND.site.id, u64::from(op), || "retained-operands", |evaluation| {
        translate::emission_seal::pops_operand(evaluation, op, stage, strict)
    });
    let form = if !H::Seal::SEALED_EVALUATION || matches!(form, OperandForm::PopsDenied) {
        form
    } else {
        hook.evaluate_case(UNSUPPORTED_OPERAND.site.id, u64::from(op), || {
            translate::emission_seal::domain::scalar_selector_class(op)
        }, |evaluation| {
            translate::emission_seal::supported_operand(evaluation, form)
        })
    };
    if H::ACTIVE {
        static DOMAINS: [OnceLock<[Projection; 2]>; 6] = [const { OnceLock::new() }; 6];
        let stage_index = match stage {
            Stage::Vertex | Stage::TessEval => 0,
            Stage::Fragment => 1,
            Stage::Compute | Stage::MeshGs(_) => 2,
        };
        let rules = [
            (POPS_OPERAND, OperandForm::PopsDenied),
            (UNSUPPORTED_OPERAND, OperandForm::Unsupported),
        ];
        // Each interval is equivalent for both checks. DPP modifiers are
        // removed by the instruction's operand decoder before this site.
        const START: [u16; 10] = [0, 128, 209, 239, 240, 249, 251, 254, 255, 256];
        let domains = DOMAINS[2 * stage_index + usize::from(strict)].get_or_init(|| rules.map(|(_, rejected)| {
            let mut domain = Projection {
                fields: "normalized source: 0=0..127,1=128..208,2=209..238,3=239,4=240..248,5=249..250,6=251..253,7=254,8=255,9=256..511",
                encodings: START.len() as u8,
                applicable_bits: 0,
                pass_bits: 0,
            };
            for (index, field) in START.into_iter().enumerate() {
                domain.observe(index as u8, Some(operand_form(field, stage, strict) != rejected));
            }
            domain
        }));
        for ((site, rejected), &domain) in rules.into_iter().zip(domains) {
            site.report(u32::from(op), form != rejected, domain, hook);
        }
        if reserved_operand(ins, op) {
            RESERVED_OPERAND.report(
                u32::from(op),
                false,
                Projection {
                    fields: "reserved normalized source encoding (source format held fixed)",
                    encodings: 1,
                    applicable_bits: 1,
                    pass_bits: 0,
                },
                hook,
            );
        }
    }
    form
}

// Extension selectors have already been normalized to their actual source.
pub(in crate::translate) fn reserved_operand(ins: &Inst, op: u16) -> bool {
    (209..=232).contains(&op)
        || matches!(ins.enc, Enc::Sop1 | Enc::Sop2 | Enc::Sopc)
            && matches!(op, 233 | 234 | 249 | 250 | 254)
}

pub(in crate::translate) const RESERVED_OPERAND_NAME: &str = RESERVED_OPERAND.site.refusal;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::translate) enum BranchForm {
    Always,
    SccZero,
    SccOne,
    MaskZero { vcc: bool, negate: bool },
    Unsupported,
}

pub(in crate::translate) fn branch_form(name: &str) -> BranchForm {
    use BranchForm::*;
    match name {
        "s_branch" => Always,
        "s_cbranch_scc0" => SccZero,
        "s_cbranch_scc1" => SccOne,
        "s_cbranch_vccz" => MaskZero {
            vcc: true,
            negate: false,
        },
        "s_cbranch_vccnz" => MaskZero {
            vcc: true,
            negate: true,
        },
        "s_cbranch_execz" => MaskZero {
            vcc: false,
            negate: false,
        },
        "s_cbranch_execnz" => MaskZero {
            vcc: false,
            negate: true,
        },
        _ => Unsupported,
    }
}

#[inline]
pub(in crate::translate) fn direct_branch<H: EmissionHook>(
    ins: &Inst,
    name: &str,
    hook: &mut H,
) -> BranchForm {
    let form = hook.evaluate_case(SOPP_BRANCH.site.id, u64::from(ins.op), || {
        ins.name().unwrap_or("unclassified-branch")
    }, |evaluation| {
        translate::emission_seal::sopp_branch(evaluation, name)
    });
    if H::ACTIVE && ins.enc == Enc::Sopp {
        static DOMAINS: OnceLock<[Projection; 2]> = OnceLock::new();
        // SOPP OP is seven bits. Only opcodes admitted by the translator's
        // branch discovery can reach this check. The other opcodes, including
        // reserved values, are outside the branch-condition predicate.
        let domains = DOMAINS.get_or_init(|| {
            [
                (0, "SOPP OP 0..63"),
                (64, "SOPP OP 64..127 (add 64 to indices)"),
            ]
            .map(|(base, fields)| {
                let mut domain = Projection {
                    fields,
                    encodings: 64,
                    applicable_bits: 0,
                    pass_bits: 0,
                };
                for index in 0..64 {
                    let mut candidate = *ins;
                    candidate.op = base + u16::from(index);
                    if candidate.branch_target().is_some() {
                        domain.observe(
                            index,
                            Some(
                                branch_form(candidate.name().unwrap_or(""))
                                    != BranchForm::Unsupported,
                            ),
                        );
                    }
                }
                domain
            })
        });
        for &domain in domains {
            if domain.applicable_bits != 0 {
                SOPP_BRANCH.report(
                    u32::from(ins.op),
                    form != BranchForm::Unsupported,
                    domain,
                    hook,
                );
            }
        }
    }
    form
}

pub(in crate::translate) fn flat_supported(enc: Enc) -> bool {
    !matches!(enc, Enc::Flat | Enc::Scratch)
}

#[inline]
pub(in crate::translate) fn flat_segment<H: EmissionHook>(
    ins: &Inst,
    hook: &mut H,
) -> Result<bool, &'static str> {
    let seg = crate::flat_segment_bits(ins.w0);
    FLAT_RESERVED.check(
        seg,
        seg != 3,
        || Projection {
            fields: if seg == 3 {
                "FLAT SEG=3 (reserved)"
            } else {
                "FLAT SEG=0,1,2 (defined)"
            },
            encodings: if seg == 3 { 1 } else { 3 },
            applicable_bits: if seg == 3 { 1 } else { 0b0111 },
            pass_bits: if seg == 3 { 0 } else { 0b0111 },
        },
        hook,
    )?;
    let pass = hook.evaluate_case(FLAT_SEGMENT.site.id, u64::from(seg), || match ins.enc {
        Enc::Flat => "flat",
        Enc::Scratch => "scratch",
        Enc::Global => "global",
        _ => "unclassified-segment",
    }, |evaluation| {
        translate::emission_seal::flat_segment(evaluation, ins.enc)
    });
    if H::ACTIVE {
        let mut domain = Projection {
            fields: "FLAT SEG: 0=flat,1=scratch,2=global,3=reserved (ISA does not name a segment)",
            encodings: 4,
            applicable_bits: 0,
            pass_bits: 0,
        };
        for (index, enc) in [Enc::Flat, Enc::Scratch, Enc::Global]
            .into_iter()
            .enumerate()
        {
            domain.observe(index as u8, Some(flat_supported(enc)));
        }
        FLAT_SEGMENT.report(seg, pass, domain, hook);
    }
    Ok(pass)
}

fn field_domain(fields: &'static str, encodings: u8, pass_bits: u64) -> Projection {
    Projection {
        fields,
        encodings,
        applicable_bits: u64::MAX >> (64 - encodings),
        pass_bits,
    }
}

#[inline]
pub(in crate::translate) fn sdwa_fields<H: EmissionHook>(
    ins: &Inst,
    word: u32,
    hook: &mut H,
) -> Result<(), &'static str> {
    // SDWAB uses these destination bits for its scalar destination. VOP1
    // has no second source. The selector codes in the other fields are
    // identical in SDWA and SDWAB.
    let mut first_error = None;
    for (rule, field, shift, width) in [
        (SDWA_DST_SEL, "SDWA DST_SEL", 8, 3),
        (SDWA_DST_U, "SDWA DST_U", 11, 2),
        (SDWA_SRC0_SEL, "SDWA/SDWAB SRC0_SEL", 16, 3),
        (SDWA_SRC1_SEL, "SDWA/SDWAB SRC1_SEL", 24, 3),
    ] {
        if (shift < 16 && ins.enc == Enc::Vopc) || (shift == 24 && ins.enc == Enc::Vop1) {
            continue;
        }
        let value = crate::bits(word, shift, width);
        let reserved = (1 << width) - 1;
        if let Err(why) = rule.check(
            value,
            value < reserved,
            || field_domain(field, reserved as u8 + 1, (1 << reserved) - 1),
            hook,
        ) {
            if !H::ACTIVE {
                return Err(why);
            }
            first_error.get_or_insert(why);
        }
    }
    first_error.map_or(Ok(()), Err)
}

#[inline]
pub(in crate::translate) fn vintrp_fields<H: EmissionHook>(
    ins: &Inst,
    hook: &mut H,
) -> Result<(), &'static str> {
    let opcode = u32::from(ins.op);
    let op = VINTRP_OP.check(
        opcode,
        opcode < 3,
        || field_domain("VINTRP OP", 4, 0b0111),
        hook,
    );
    if !H::ACTIVE {
        op?;
    }
    let attr = ins.intrp_attr();
    let attr = VINTRP_ATTR.check(
        attr,
        attr <= 32,
        || field_domain("VINTRP ATTR", 64, (1 << 33) - 1),
        hook,
    );
    if !H::ACTIVE {
        attr?;
    }
    let source = if opcode == 2 {
        let selector = u32::from(ins.intrp_vsrc() & 3);
        VINTRP_MOV_SRC.check(
            selector,
            selector < 3,
            || field_domain("VINTRP MOV VSRC[1:0]", 4, 0b0111),
            hook,
        )
    } else {
        Ok(())
    };
    op.and(attr).and(source)
}

#[inline]
pub(in crate::translate) fn image_dmask<H: EmissionHook>(
    ins: &Inst,
    name: &str,
    hook: &mut H,
) -> Result<(), &'static str> {
    let mask = ins.mimg_dmask();
    if let Some(atomic) = name.strip_prefix("image_atomic_") {
        let (word, pair) = if matches!(atomic, "cmpswap" | "fcmpswap") {
            (3, 15)
        } else {
            (1, 3)
        };
        let legal = (1 << word) | (1 << pair);
        ATOMIC_DMASK.check(
            mask,
            legal & (1 << mask) != 0,
            || {
                field_domain(
                    if word == 3 {
                        "MIMG compare-swap DMASK"
                    } else {
                        "MIMG other atomic DMASK"
                    },
                    16,
                    legal,
                )
            },
            hook,
        )?;
        ATOMIC_WIDTH.check(
            mask,
            mask == word,
            || Projection {
                fields: if word == 3 {
                    "MIMG compare-swap DMASK (defined widths)"
                } else {
                    "MIMG other atomic DMASK (defined widths)"
                },
                encodings: 16,
                applicable_bits: legal,
                pass_bits: 1 << word,
            },
            hook,
        )?;
    } else if name.starts_with("image_gather4") {
        GATHER_DMASK.check(
            mask,
            mask.is_power_of_two(),
            || field_domain("MIMG gather DMASK", 16, 0x116),
            hook,
        )?;
    }
    Ok(())
}

#[inline]
pub(in crate::translate) fn export_fields<H: EmissionHook>(
    ins: &Inst,
    hook: &mut H,
) -> Result<(), &'static str> {
    use translate::mem::{self, ExportTarget};
    let target = ins.exp_target();
    let defined = EXP_TARGET.check(
        target,
        mem::export_target(target) != ExportTarget::Undefined,
        || {
            let bits = (0..64)
                .filter(|&n| mem::export_target(n) != ExportTarget::Undefined)
                .fold(0, |mask, n| mask | 1 << n);
            field_domain("EXP TARGET", 64, bits)
        },
        hook,
    );
    if !H::ACTIVE {
        defined?;
    }
    let mask = ins.exp_en();
    let packed = if ins.exp_compr() {
        EXP_COMPRESSED_EN.check(
            mask,
            mem::packed_export_enable_supported(mask),
            || field_domain("EXP COMPR=1 EN", 16, 0x9009),
            hook,
        )
    } else {
        Ok(())
    };
    if !H::ACTIVE {
        packed?;
    }
    // EN=0 is the no-write form for the NULL target (ISA Table 106) and, by the rule
    // `export_enable_empty_color_no_write` (`translate::mem::EXPORT_ENABLE_EMPTY_COLOR_NO_WRITE`), for MRT0-7 and MRTZ (targets 0-9);
    // POS0-4, PRIM and PARAM keep the named refusal, no source defines them.
    let empty = EXP_EMPTY_EN.check(
        mask,
        mask != 0 || target <= 9,
        || {
            field_domain(
                if target <= 9 {
                    "EXP EN (colour, depth and NULL targets)"
                } else {
                    "EXP EN (position, primitive and parameter targets)"
                },
                16,
                if target <= 9 { 0xffff } else { 0xfffe },
            )
        },
        hook,
    );
    defined.and(packed).and(empty)
}

/// The append proof reads only the known stage, wave and group geometry.
/// It needs no descriptor or shader binary specialization.
pub fn append_proofs(
    code: &[Inst],
    stage: Stage,
    wave64: bool,
    local: [u32; 3],
    mut visit: impl FnMut(Visit),
) {
    if stage != Stage::Compute || translate::has_append(code) {
        let _ = translate::subgroup_append_proof(
            code,
            stage,
            wave64,
            local,
            &mut ReportEmission(|row| visit(shadow_visit(row))),
        );
    }
}

/// Evaluate the FLAT family even when a missing resource cannot produce a
/// complete translation. No address or resource operands enter SEG's check.
pub fn memory_segment(ins: &Inst, mut visit: impl FnMut(Visit)) {
    if matches!(ins.enc, Enc::Flat | Enc::Scratch | Enc::Global) {
        let _ = flat_segment(ins, &mut ReportEmission(|row| visit(shadow_visit(row))));
    }
}

/// Inspect the full native lowering when its specialization is available.
pub fn emission(
    code: &[Inst],
    plan: &Plan,
    spec: &Spec,
    frame: SgFrame,
    subgroup_lanes: u32,
    pops_memory_model: bool,
    mut visit: impl FnMut(Visit),
) -> R<Output> {
    let mut observed = Vec::new();
    let result = translate::translate_emission(
        code,
        plan,
        spec,
        frame,
        subgroup_lanes,
        true,
        pops_memory_model,
        ReportEmission(|row| observed.push(row)),
    );
    if result.is_err() {
        shadow::after_refusal(
            code,
            EmissionInputs {
                stage: spec.stage,
                plan: Some(plan),
                spec: Some(spec),
                wave64: Some(spec.wave64),
                local: Some(spec.cs_local_size),
                pops_memory_model,
                prefix_only: false,
                spec_assumption: None,
            },
            &mut observed,
            frame,
            subgroup_lanes,
        );
    } else if !observed.iter().any(|row| row.site == &APPEND_STAGE.site)
        && (spec.stage == Stage::Compute || translate::has_append(code))
    {
        // A successful ordinary translation can still have an append that
        // would fail the optional subgroup lowering's proof.
        append_proofs(code, spec.stage, spec.wave64, spec.cs_local_size, |row| {
            observed.push(shadow::conditional(
                row,
                "subgroup append lowering is selected",
            ));
        });
    }
    observed.into_iter().for_each(&mut visit);
    result
}

/// Evaluate a fully typed candidate form which the replay has not observed
/// the store selecting. This never supplies a shader to the dispatch.
pub fn emission_candidate(
    code: &[Inst],
    plan: &Plan,
    spec: &Spec,
    frame: SgFrame,
    subgroup_lanes: u32,
    pops_memory_model: bool,
    assumption: &'static str,
    mut visit: impl FnMut(Visit),
) {
    let _ = emission(
        code,
        plan,
        spec,
        frame,
        subgroup_lanes,
        pops_memory_model,
        |row| {
            visit(shadow::conditional(row, assumption));
        },
    );
}

#[cfg(test)]
mod tests;
