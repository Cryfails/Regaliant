//! Private replay facts. Nothing in this module decides which native commands run.

use super::Frame;
use super::super::seam::{BufRef, Recorder, Unrun};
use crate::gpu::native_frame::compute::{At, GuestRange, Verdict};
use crate::gpu::native_frame::images::{ImageDiagnostics, WithImageWhatIf};
use crate::gpu::native_frame::reader::Flow;
use std::{collections::{BTreeMap, BTreeSet}, fmt::Write};

#[cfg(test)]
mod tests;
#[cfg(test)]
pub(crate) mod pops_checks;
#[cfg(test)]
pub(crate) mod emission_checks;
#[cfg(test)]
pub(crate) mod translator_inputs;
#[cfg(test)]
pub(crate) mod witness_audit;
mod transfer;
pub(crate) mod game_memory;
#[cfg(not(test))]
pub(in crate::gpu::native_frame) mod table_readback;
#[cfg(test)]
pub(crate) mod table_readback;
pub(crate) mod wiftrans_rdna;
pub(crate) mod shader_probe;
pub(crate) mod wifcomp;
pub(crate) mod wifdraw;
pub(crate) mod wifimg;
pub(crate) mod wifrange;
pub(crate) mod wiftrans;
pub(crate) mod wiftrans_stage;
pub(crate) mod translation_seal;

pub(crate) use rdna::seal::{Off, On};
use rdna::seal::{Evaluation, EvaluationPolicy, Input, WitnessBatch};
use crate::gpu::native_frame::effects::{LabelBook, fixcompa_capture};
use std::sync::Arc;
use crate::seal_audit::{self, replay};

mod sealed {
    pub trait Sealed {}
    impl Sealed for super::Off {}
    impl Sealed for super::On {}
}

pub(crate) trait Policy: sealed::Sealed + EvaluationPolicy {
    const ENABLED: bool;
    type Frame: Default;
    type Totals: Default;
    type StoreVgprs: Default;
    type CpSealFrame;
    type CpSealQueue;
    type Images<I: ImageDiagnostics>: ImageDiagnostics;
    type WriterFence: super::writer_log::WriterFence;

    fn store_vgpr_input(state: &mut Self::StoreVgprs, id: u64, shader: ash::vk::ShaderEXT, words: &[u32]);
    fn store_vgpr_inputs(state: &Self::StoreVgprs) -> &crate::seal_audit::translation_replay::StoreVgprInputs;

    fn start(_: usize) -> Self::Frame { Self::Frame::default() }
    fn cp_seal_frame(book: &Arc<LabelBook>, capture: u64) -> Self::CpSealFrame;
    fn finish_cp_seal(frame: Self::CpSealFrame) -> Vec<WitnessBatch>;
    fn cp_seal_queue(book: &Arc<LabelBook>) -> Self::CpSealQueue;
    fn cp_evaluation(
        queue: &mut Self::CpSealQueue, input: impl FnOnce(u64) -> Input,
    ) -> Option<Evaluation<'_, On>>;
    fn set_device_seal(batch: WitnessBatch) -> Self::Batch;
    fn attach_device_seal(state: &mut Scope, batch: Self::Batch);
    fn seal_batch(state: &mut Self::Frame) -> &mut Self::Batch;
    fn collecting(state: &mut Self::Frame) -> &mut Scope;
    fn finish(state: Self::Frame, frame: &Frame, totals: &mut Self::Totals, text: &mut String) {
        Self::finish_spilled(state, frame, totals, text, None)
    }
    /// `finish`, moving the report text to `spill` as it grows. With a spool every byte of the report, the last chunk
    /// included, is in the file when this returns and `text` is empty.
    fn finish_spilled(state: Self::Frame, frame: &Frame, totals: &mut Self::Totals, text: &mut String,
        spill: Option<&mut crate::seal_audit::spill::Spill>);
    fn text(totals: &Self::Totals, text: &mut String);
}

impl Policy for Off {
    const ENABLED: bool = false;
    type Frame = ();
    type Totals = ();
    type StoreVgprs = ();
    type CpSealFrame = ();
    type CpSealQueue = ();
    type Images<I: ImageDiagnostics> = I;
    type WriterFence = ();

    #[inline(always)]
    fn store_vgpr_input(_: &mut (), _: u64, _: ash::vk::ShaderEXT, _: &[u32]) {}
    fn store_vgpr_inputs(_: &()) -> &crate::seal_audit::translation_replay::StoreVgprInputs {
        unreachable!("WhatIf is disabled")
    }

    #[inline(always)]
    fn cp_seal_frame(_: &Arc<LabelBook>, _: u64) {}
    #[inline(always)]
    fn finish_cp_seal(_: ()) -> Vec<WitnessBatch> { Vec::new() }
    #[inline(always)]
    fn cp_seal_queue(_: &Arc<LabelBook>) {}
    #[inline(always)]
    fn cp_evaluation(_: &mut (), _: impl FnOnce(u64) -> Input) -> Option<Evaluation<'_, On>> { None }
    #[inline(always)]
    fn seal_batch(state: &mut ()) -> &mut () { state }
    #[inline(always)]
    fn set_device_seal(_: WitnessBatch) {}
    #[inline(always)]
    fn attach_device_seal(_: &mut Scope, _: ()) {}
    fn collecting(_: &mut ()) -> &mut Scope { unreachable!("WhatIf is disabled") }
    #[inline(always)]
    fn finish_spilled(_: (), _: &Frame, _: &mut (), _: &mut String, _: Option<&mut crate::seal_audit::spill::Spill>) {}
    #[inline(always)]
    fn text(_: &(), _: &mut String) {}
}

impl Policy for On {
    const ENABLED: bool = true;
    type Frame = Scope;
    type Totals = Summary;
    type StoreVgprs = crate::seal_audit::translation_replay::StoreVgprInputs;
    type CpSealFrame = fixcompa_capture::Capture;
    type CpSealQueue = fixcompa_capture::Queue;
    type Images<I: ImageDiagnostics> = WithImageWhatIf<I>;
    type WriterFence = super::writer_log::WriterFences;

    fn store_vgpr_input(state: &mut Self::StoreVgprs, id: u64, shader: ash::vk::ShaderEXT, words: &[u32]) {
        state.insert(id, shader, words);
    }
    fn store_vgpr_inputs(state: &Self::StoreVgprs) -> &Self::StoreVgprs { state }

    fn start(capture: usize) -> Scope {
        Scope {
            sealed_capture: Some(capture as u64),
            sealed_run: Some(rdna::seal::Run::Replay { capture: capture as u64 }),
            ..Scope::default()
        }
    }
    fn cp_seal_frame(book: &Arc<LabelBook>, capture: u64) -> Self::CpSealFrame {
        fixcompa_capture::Capture::start(book, capture)
    }
    fn finish_cp_seal(frame: Self::CpSealFrame) -> Vec<WitnessBatch> { frame.finish() }
    fn cp_seal_queue(book: &Arc<LabelBook>) -> Self::CpSealQueue {
        fixcompa_capture::Queue::attach(book)
    }
    fn cp_evaluation(
        queue: &mut Self::CpSealQueue, input: impl FnOnce(u64) -> Input,
    ) -> Option<Evaluation<'_, On>> { queue.begin(input) }

    fn seal_batch(state: &mut Scope) -> &mut rdna::seal::WitnessBatch { &mut state.sealed }
    fn set_device_seal(batch: WitnessBatch) -> Self::Batch { batch }
    fn attach_device_seal(state: &mut Scope, batch: Self::Batch) { state.device_seal = batch; }
    fn collecting(state: &mut Scope) -> &mut Scope { state }
    fn finish_spilled(mut state: Scope, frame: &Frame, totals: &mut Summary, text: &mut String,
        spill: Option<&mut crate::seal_audit::spill::Spill>) {
        let probes = std::mem::take(&mut state.table_probes);
        probes.finish(state.fenced, &mut state);
        state.canonical(frame);
        state.finish_shader_probes();
        state.report_spilled(frame.frame, text, totals, spill);
    }
    fn text(totals: &Summary, text: &mut String) {
        totals.text(text);
    }
}

/// Stable report IDs. The rule owner supplies operands and the outcome.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Rule {
    PacketLength,
    Predication,
    DispatchEnable,
    DispatchInitiator,
    DispatchPartial,
    DispatchStart,
    DispatchZero,
    ArgumentPlacement,
    ArgumentWriter,
    IndirectGroups,
    ArgumentSnapshot,
    DirectAlignment,
    DirectBase,
    DrawPredication,
    DrawRoute,
    DrawIndexType,
    DrawRestartIndex,
    DrawInitiator,
    DrawVgtState,
    DrawCoverage(wifdraw::RuleId),
    TextureSelect,
    CopySource,
    CopyTarget,
    CopyLength,
    CopySourceAlignment,
    CopyTargetAlignment,
    CopyLengthAlignment,
    CopyOverlap,
    FillTarget,
    FillZero,
    FillAlignment,
    CpRecord,
    WifComp(wifcomp::Check),
    Image(wifimg::Rule),
    Range(wifrange::RangeRule),
    WifTrans(wiftrans::Check),
}

impl Rule {
    fn metadata_with_draw(self, draw_rules: &wifdraw::RuleTable) -> (&'static str, &'static str, &'static str) {
        if let Self::DrawCoverage(id) = self { let rule = draw_rules.get(id); (rule.id, rule.reason, rule.source) } else { self.metadata() }
    }

    fn metadata(self) -> (&'static str, &'static str, &'static str) {
        use crate::gpu::native_frame::{compute::refusal as cs, issue::barrier::CP_UNALIGNED};
        match self {
            Self::PacketLength => ("packet.payload", "packet_payload_short", "AMD PAL ME/MEC/PFP packet SIZEDW; reader.pm4_min"),
            Self::Predication => ("dispatch.predication", cs::PREDICATION_UNPROVEN, "AGC command header and SET_PREDICATION; compute.run_observation"),
            Self::DispatchEnable => ("dispatch.shader_enable", "-", "Mesa gfx103 COMPUTE_DISPATCH_INITIATOR.COMPUTE_SHADER_EN"),
            Self::DispatchInitiator => ("dispatch.initiator", cs::INITIATOR_BITS_UNKNOWN, "AMD GFX10.3 COMPUTE_DISPATCH_INITIATOR; compute.initiator_refusal"),
            Self::DispatchPartial => ("dispatch.partial", cs::PARTIAL_GROUP, "Mesa gfx103 COMPUTE_NUM_THREAD_X/Y/Z.NUM_THREAD_PARTIAL_FULL"),
            Self::DispatchStart => ("dispatch.indirect.start", cs::INDIRECT_DISPATCH_START_OFFSET, "Vulkan VkDispatchIndirectCommand and vkCmdDispatchBase parameters"),
            Self::DispatchZero => ("dispatch.zero_work", "-", "Vulkan vkCmdDispatch and VkDispatchIndirectCommand"),
            Self::ArgumentPlacement => ("dispatch.indirect.placement", cs::BUFFER_UNRESOLVED, "issue.Arena::locate"),
            Self::ArgumentWriter => ("dispatch.indirect.writer", cs::INDIRECT_ARGS_UNRUN_WRITER, "issue.Unrun at command entry"),
            Self::IndirectGroups => ("dispatch.indirect.groups", cs::INDIRECT_GROUPS_OVER_LIMIT, "VUID-VkDispatchIndirectCommand-x-00417/y-00418/z-00419; JOB_ARGS"),
            Self::ArgumentSnapshot => ("dispatch.indirect.snapshot", "snapshot_unavailable", "Vulkan vkCmdCopyBuffer and Synchronization2 at command time"),
            Self::DirectAlignment => ("dispatch.direct.alignment", cs::DISPATCH_START_NOT_GROUP_ALIGNED, "Mesa gfx103 COMPUTE_START and COMPUTE_NUM_THREAD; compute.direct_launch"),
            Self::DirectBase => ("dispatch.direct.base", cs::DISPATCH_BASE_OVER_LIMIT, "vkCmdDispatchBase valid usage; compute.direct_launch"),
            Self::DrawPredication => ("draw.predication", "draw_predicated", "AGC command header and SET_PREDICATION; DrawLane::run"),
            Self::DrawRoute => ("draw.color_route", "-", "Mesa gfx103 CB_COLOR_CONTROL.MODE; targets::cb_mode"),
            Self::DrawIndexType => ("draw.index.type", "index_type_unsupported", "Mesa gfx103 VGT_INDEX_TYPE.INDEX_TYPE"),
            Self::DrawRestartIndex => ("draw.index.restart", "restart_index_unsupported", "Vulkan Fixed-Function Vertex Processing / Primitive Restart"),
            Self::DrawInitiator => ("draw.initiator.field", "-", "Mesa gfx103 VGT_DRAW_INITIATOR and AMD PAL draw packet forms"),
            Self::DrawVgtState => ("draw.vgt.field", "-", "Mesa gfx103 VGT registers and AMD gc_10_3_0_sh_mask"),
            Self::DrawCoverage(_) => unreachable!("draw metadata requires its rule table"),
            Self::TextureSelect => ("texture.component_select", "texture_dst_sel_unmapped", "AMD RDNA2 ISA table 45; images::tsharp::component"),
            Self::CopySource => ("cp.copy.source", "-", "issue.Arena::locate"),
            Self::CopyTarget => ("cp.copy.destination", "-", "issue.FrameSpace::place_write"),
            Self::CopyLength => ("cp.copy.length", "cp_copy_length", "VUID-VkBufferCopy-size-01988; issue.VkRecorder::cp_copy"),
            Self::CopySourceAlignment => ("cp.copy.source_alignment", CP_UNALIGNED, "issue.VkRecorder::cp_copy dword rule"),
            Self::CopyTargetAlignment => ("cp.copy.destination_alignment", CP_UNALIGNED, "issue.VkRecorder::cp_copy dword rule"),
            Self::CopyLengthAlignment => ("cp.copy.length_alignment", CP_UNALIGNED, "issue.VkRecorder::cp_copy dword rule"),
            Self::CopyOverlap => ("cp.copy.overlap", "cp_copy_overlap", "VUID-vkCmdCopyBuffer-pRegions-00117"),
            Self::FillTarget => ("cp.fill.destination", "-", "issue.FrameSpace::place_write"),
            Self::FillZero => ("cp.fill.zero", "-", "VUID-vkCmdFillBuffer-size-00026; issue.VkRecorder::cp_fill"),
            Self::FillAlignment => ("cp.fill.alignment", CP_UNALIGNED, "VUID-vkCmdFillBuffer-dstOffset-00025 and size-00028"),
            Self::WifComp(check) => check.metadata(),
            Self::CpRecord => ("cp.record", "-", "issue.World::cp_op actual recorder return"),
            Self::Image(rule) => (rule.id, rule.reason, rule.source),
            Self::Range(rule) => rule.metadata(),
            Self::WifTrans(check) => check.metadata(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Outcome {
    Exact(bool),
    Selector { taken: bool, route: &'static str },
    /// The complete domain of this replay policy selects one side.
    Policy { pass: bool },
    /// A selected arm or the input encodings that select it.
    Disposition { route: &'static str, encodings: Option<u64> },
    Assumed { pass: bool, proof: &'static str },
    Tainted { pass: bool, source: &'static str },
    AssumedSelector { taken: bool, proof: &'static str, route: &'static str },
    ImageFenceTainted { pass: bool, specimen: &'static str },
    TaintedPredicate { pass: bool, source: &'static str },
    /// A value supplied by the existing lax replay route, with its original refusal.
    TaintedWord(&'static str),
    StageTainted { pass: bool, source: &'static str },
    StaticPolicy { taken: bool, proof: &'static str },
    /// For an unsigned field, the exact pass interval is 0 through this value.
    Interval { pass_through: u32 },
    MaskedInterval { pass_through: u32, known_mask: u32, known_value: u32 },
    /// A closed passing interval inside a source-defined unsigned domain.
    UnsignedWindow { lo: u64, hi: u64, max: u64 },
    U32EdgeWindows { low_end: u32, high_start: u32 },
    /// Unsigned domain with a passing prefix plus values with one residue.
    PrefixOrMultiple { max: u32, prefix: u32, divisor: u32 },
    /// A nontrivial exact partition of a joint encoded domain.
    Relation { domain: &'static str, passes_if: &'static str },
    DescriptorDomain(DescriptorDomain),
    /// All encoded values in a small field, with one pass bit per value.
    Finite { encodings: u8, pass_bits: u64 },
    SampleModes { feasible: u64, pass_bits: u64 },
    UserSgprCounts { feasible: u64, pass_bits: u64 },
    ProgramEnable { known_mask: u64, known_bits: u64 },
    InterfaceDomain { success_possible: bool, failure_possible: bool },
    StageSpecDomain { passes: bool, fails: bool },
    PacketExtentDomain { counted_passes: u16, single_fits: bool },
    VertexOutputDomain { reads_layout: bool },
    RdnaProjection(rdna::translate::what_if::Projection),
    RdnaMasked(rdna::translate::what_if::Masked),
    RdnaBounded(rdna::translate::what_if::Bounded),
    RdnaEmission(rdna::translate::what_if::NativeEmission),
    DescriptorClasses { passed: u128, failed: u128 },
    RdnaNative(rdna::translate::what_if::NativePredicate),
    RdnaOpcodes(&'static rdna::translate::what_if::OpcodeDomain),
    RdnaWaveProof(rdna::translate::what_if::NativePredicate),
    RdnaWaveProjection(rdna::translate::what_if::Projection),
    RdnaWaveMasked(rdna::translate::what_if::Masked),
    /// Compare only the bits the real rule reads. Other bits are unconstrained.
    MaskEqual { mask: u32, expected: u32 },
    DrawDomain(wifdraw::Domain),
    DrawTainted { pass: bool, evidence: &'static str },
    /// Two independently missing dwords compared by the real predicate.
    WordEquality,
    /// Each missing AGC register pair independently carries a 16-bit offset.
    PairOffsets { pairs: u32, last_register: u32 },
    /// Exact partition of a missing AGC BRANCH operand after masking.
    MaskedBranch { func: u32, mask: u64, reference: u64, can_take: bool, can_skip: bool },
    /// The defined BRANCH target on every feasible side of the masked comparison.
    BranchTargets { func: u32, mask: u64, reference: u64, feasible: u8, pass: u8 },
    ProbeObserved { groups: [u32; 3], pc: u32, register: u32, missing_users: u32, slot: u32, hits: u32, identity: [u32; 3] },
    ProbeOverflow { reserved: u32, slots: u32 },
    /// A boolean guard on independently missing u32 counts. Both outcomes are possible.
    ZeroDepends,
    WifComp(wifcomp::Domain),
    ImageDomain(wifimg::Domain),
    ImageValues { set: wifimg::wifimg_create::Set, actual: Option<bool> },
    ImageTainted { source: &'static str, pass: bool },
    ImageFenceDomain(wifimg::fence::Domain),
    NotApplicable(&'static str),
    /// An external result that needs the actual operation.
    Residual(&'static str),
    RuntimeCall(&'static str),
    Unresolved(&'static str),
}

/// Exact partitions for coupled descriptor fields, under the operands that
/// the command already proves. The owner computes singleton outcomes with
/// the same predicate its native decoder uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum DescriptorDomain {
    BufferExtent,
    CubeLayers { ty: Option<u32> },
    MsaaSamples { max_mip: Option<u32> },
    MipRange { storage: bool, max_mip: Option<u32>, longest_lo: u32, longest_hi: u32 },
    LinearPitch { divisor: Option<u32>, widths: (u32, u32, u32), pitch: Option<u32> },
    SamplerLod { mip: Option<u32> },
    SamplerBias { perf_mod: Option<u8>, limit_256: u32 },
    TexelAlignment { element: u32, alignment: u64 },
}

impl DescriptorDomain {
    fn label(self) -> &'static str {
        match self {
            Self::MsaaSamples { max_mip: Some(mip) } if !(1..=3).contains(&mip) => "FAILS-FOR-ALL",
            Self::LinearPitch { divisor, widths: (min, _, _), pitch }
                if min == 16384 || pitch.is_some_and(|pitch| pitch == 1 || pitch < min
                    || pitch % divisor.unwrap_or(256) == 0) => "PASSES-FOR-ALL",
            Self::LinearPitch { divisor: Some(_), widths: (_, max, _), pitch: Some(pitch) }
                if pitch >= max => "FAILS-FOR-ALL",
            Self::TexelAlignment { element, alignment } if element == 1 || alignment == 1 => "PASSES-FOR-ALL",
            _ => "DEPENDS",
        }
    }
}

impl std::fmt::Display for DescriptorDomain {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::BufferExtent => f.write_str("domain=NUM_RECORDS:u32,OOB_SELECT:0..=3 fail_if=NUM_RECORDS>0&OOB_SELECT_IN_1_2"),
            Self::CubeLayers { ty } => {
                write!(f, "domain=TYPE:{},DEPTH:1..=8192,BASE_ARRAY:0..=8191 ",
                    if ty.is_some() { "11" } else { "0..=15" })?;
                if ty.is_none() {
                    f.write_str("fail_if=TYPE_NOT_IN_9_10_11_13_14_15|")?;
                } else {
                    f.write_str("fail_if=")?;
                }
                f.write_str("(TYPE=11&(DEPTH<=BASE_ARRAY|(DEPTH-BASE_ARRAY)%6!=0))")
            }
            Self::MsaaSamples { max_mip } => {
                f.write_str("domain=TYPE:14..=15,BASE_LEVEL:0..=15,LAST_LEVEL:0..=15,MAX_MIP:")?;
                field_or_range(f, max_mip, "0..=15")?;
                f.write_str(" fail_if=BASE_LEVEL!=0|LAST_LEVEL_NOT_IN_1_2_3|MAX_MIP!=LAST_LEVEL")
            }
            Self::MipRange { storage, max_mip, longest_lo, longest_hi } => {
                write!(f, "domain=BASE_LEVEL:0..=15,LAST_LEVEL:0..=15,longest:{longest_lo}..={longest_hi},MAX_MIP:")?;
                field_or_range(f, max_mip, "0..=15")?;
                write!(f, " levels=MAX_MIP==0?LAST_LEVEL+1:MAX_MIP+1 last={} fail_if=last<BASE_LEVEL|last>=levels|longest<2^(levels-1)",
                    if storage { "BASE_LEVEL" } else { "LAST_LEVEL" })
            }
            Self::LinearPitch { divisor, widths: (min, max, step), pitch } => {
                write!(f, "domain=WIDTH:{min}..={max}/step{step},PITCH:")?;
                field_or_range(f, pitch, "1..=16384")?;
                if let Some(divisor) = divisor {
                    write!(f, " divisor={divisor}")?;
                } else {
                    f.write_str(",FORMAT:0..=511 divisor=(block?4:1)*(256/element_bytes_from_format_table)")?;
                }
                f.write_str(" fail_if=format_has_linear_pitch&PITCH!=1&PITCH>=WIDTH&PITCH%divisor!=0")
            }
            Self::SamplerLod { mip } => {
                f.write_str("domain=MIN_LOD:0..=4095,MAX_LOD:0..=4095,MIP_FILTER:")?;
                field_or_range(f, mip, "0..=2")?;
                f.write_str(" fail_if=MIP_FILTER!=0&MAX_LOD<MIN_LOD")
            }
            Self::SamplerBias { perf_mod, limit_256 } => {
                f.write_str("domain=PRIMARY:-8192..=8191,SECONDARY:-32..=31,PERF_MOD:")?;
                field_or_range(f, perf_mod, "0..=7")?;
                write!(f, " fail_if=abs(PRIMARY+round_half_away(SECONDARY*16*PERF_MOD/7))>{limit_256}")
            }
            Self::TexelAlignment { element, alignment } =>
                write!(f, "domain=offset:u64 element={element} alignment={alignment} fail_if=no_k_in_0..={alignment}_with_k*element<=offset_and_(offset-k*element)%alignment=0"),
        }
    }
}

fn field_or_range(f: &mut std::fmt::Formatter<'_>, field: Option<impl std::fmt::Display>, domain: &str) -> std::fmt::Result {
    match field {
        Some(value) => write!(f, "{value}"),
        None => f.write_str(domain),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Blocker {
    source: &'static str,
    writer: Option<u64>,
    base: u64,
    len: u64,
    epoch: u64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct NativePredicate {
    name: &'static str,
    source: &'static std::panic::Location<'static>,
}

impl NativePredicate {
    #[track_caller]
    pub(crate) fn here(name: &'static str) -> Self {
        Self { name, source: std::panic::Location::caller() }
    }
}

#[derive(Clone, Debug)]
struct Check {
    compute_native: Option<wifcomp::NativePredicate>,
    rule: Rule,
    predicate: Option<wifrange::PredicateVisit>,
    part: u8,
    records: Option<wifdraw::RecordSet>,
    native: Option<wifdraw::NativePredicate>,
    outcome: Outcome,
    native_copy_predicate: bool,
    value: Option<u64>,
    reason: Option<&'static str>,
    translation_native: Option<TranslationPredicate>,
    range_guard: Option<&'static str>,
    assumption: Option<&'static str>,
    site: Option<wifrange::Site>,
    range_native: Option<NativePredicate>,
    guard: wifdraw::GuardId,
    image_native: Option<wifimg::fence::NativePredicate>,
    blockers: Vec<Blocker>,
    #[cfg(test)]
    native_predicate: bool,
}

impl Check {
    fn from_predicate(rule: Rule, part: u8, outcome: Outcome, value: Option<u64>,
        reason: Option<&'static str>, blockers: Vec<Blocker>,
    ) -> Self {
        Self {
            rule, part, outcome, value, reason, blockers, guard: Default::default(),
            range_guard: None, assumption: None, site: None, range_native: None,
            predicate: None, translation_native: None, compute_native: None, image_native: None, native: None, records: None, native_copy_predicate: false,
            #[cfg(test)]
            native_predicate: true,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum TranslationPredicate {
    Reader(crate::gpu::native_frame::reader::ReaderPredicateVisit),
    Stage(crate::gpu::native_frame::stagedecode::StagePredicateVisit),
}

#[derive(Clone, Copy)]
struct Packet {
    opcode: u32,
    header: u32,
    words: u64,
    predicated: bool,
    end: Option<(Flow, Option<u32>)>,
}

#[derive(Clone, Copy)]
pub(crate) struct Indirect {
    pub values: [Option<u32>; 3],
    pub partial: [(u32, u32); 3],
    pub local: [Option<u32>; 3],
    pub max_groups: [u32; 3],
    pub start: [Option<u32>; 3],
    pub threads: bool,
    pub epoch: u64,
}

#[derive(Default)]
pub(crate) struct Scope {
    pub(crate) writer_source: Option<(At, super::writer_log::Origin)>,
    pub(crate) draw_carry: Vec<wifdraw::CarryCheck>,
    draw_rules: wifdraw::RuleTable,
    guards: wifdraw::GuardTable,
    pub(crate) sealed: rdna::seal::WitnessBatch,
    pub(crate) translation_seal: crate::seal_audit::translation_replay::Capture,
    seal_memory_shadows: rdna::seal::Shadows,
    pub(crate) sealed_capture: Option<u64>,
    pub(crate) sealed_translations: Vec<translation_seal::Adopted>,
    translation_shadows: translation_seal::ShadowReports,
    translation_selections: translation_seal::Selections,
    target_sealed: Vec<(rdna::seal::RowKey<'static>, Option<rdna::seal::WitnessBatch>)>,
    sealed_run: Option<rdna::seal::Run>,
    draw_shadows: rdna::seal::Shadows,
    pub(crate) seal_replay: Option<(u64, u64)>,
    image_sealed: Vec<rdna::seal::WitnessBatch>,
    image_command_shadows: Vec<rdna::seal::Shadows>,
    pub(in crate::gpu::native_frame) image_shadows: rdna::seal::Shadows,
    fenced_resolver_uses: Option<crate::gpu::native_frame::ring::FencedResolverUses>,
    range_seal_capture: Option<(u64, u64)>,
    range_call_batches: Vec<rdna::seal::WitnessBatch>,
    range_expected: Vec<rdna::seal::Input>,
    replay_findings: Vec<ReplayFinding>,
    /// The reads of the game's own memory, one counter per command (fixm4unrec).
    pub(crate) game_memory: game_memory::GameMemory,
    fill_program_sealed: WitnessBatch,
    overwrite_requests: WitnessBatch,
    device_seal: WitnessBatch,
    compute_shadows: rdna::seal::Shadows,
    pub(in crate::gpu::native_frame) native_seal_capture: Option<u64>,
    pub(in crate::gpu::native_frame) cp_seal_batches: Vec<WitnessBatch>,
    fixcompc_offer: u64,
    fixcompc_completion: Option<(u64, At)>,
    pub(crate) translation_draw: crate::gpu::native_frame::draw::DrawReceiptProgress,
    pub(crate) translation_compute: Option<crate::gpu::native_frame::compute::SelectedComputeReceipt>,
    packets: BTreeMap<At, Packet>,
    checks: BTreeMap<At, Vec<Check>>,
    tails: BTreeSet<(At, Option<u128>, &'static str)>,
    canonical: BTreeMap<At, (Option<Verdict>, Option<String>)>,
    residual: BTreeMap<At, BTreeSet<String>>,
    events: BTreeSet<String>,
    fenced: bool,
    transfer: Option<transfer::Buffer>,
    transfer_unavailable: Option<&'static str>,
    transfer_budget: transfer::Budget,
    snapshots: Vec<Snapshot>,
    draw_snapshots: Vec<wifdraw::indirect::Snapshot>,
    pub(in crate::gpu::native_frame) shader_probe: table_readback::Probe,
    cp_completion: Vec<(At, usize)>,
    proof_shapes: BTreeMap<(u64, u64, u16), Vec<wifcomp::ProofVisit>>,
    early_indirect: BTreeMap<At, (GuestRange, Indirect)>,
    image_visits: Vec<wifimg::Visit>,
    pub(in crate::gpu::native_frame) picture_what_if_cursor: usize,
    table_refusals: BTreeMap<(u32, u64), Vec<crate::gpu::native_frame::ring::TableRefusal>>,
    table_probes: wifrange::table_probe::Queue,
    table_slots_observed: BTreeSet<(At, usize)>,
    pub(crate) pending_stage_writers: Vec<crate::gpu::native_frame::stagedecode::writer_seal::Pending>,
    pub(in crate::gpu::native_frame) stage_writers: Option<super::StageWriterView>,
    /// The draw command's executed-write view at its read position, for its attachment LOAD producers.
    pub(in crate::gpu::native_frame) attachment_writers: Option<super::StageWriterView>,
    /// The producers the draw command's LOAD slots were given by that view (fixm3b1b), for its clean-inputs decision.
    pub(in crate::gpu::native_frame) command_load_writers: Vec<Result<wifdraw::attach_t::AttachmentWriter, &'static str>>,
    pub(crate) shader_checks: wiftrans::ShaderChecks,
    rdna_programs: wiftrans_rdna::Programs,
    pub(crate) shader_probes: shader_probe::Queue,
    private_shader_cost: shader_probe::Cost,
}

struct Snapshot {
    at: At,
    range: GuestRange,
    facts: Indirect,
    slot: usize,
    writers: Option<super::WriterView>,
}

struct ReplayFinding {
    at: At,
    row: Option<rdna::seal::RowKey<'static>>,
    provider: &'static str,
    reason: &'static str,
    detail: String,
}

pub(in crate::gpu::native_frame) const DRAW_RECORDING_BATCH_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    family: "wifdraw", owner: "issue/barrier.rs::VkRecorder::submit_wait_with_draw_seal",
    check: "draw.recording.batch_result", part: "batch",
    prerequisite: "result of ending or submitting a replay recorder batch",
};

impl Scope {
    pub(crate) fn replay_finding(
        &mut self, at: At, row: Option<rdna::seal::RowKey<'static>>, provider: &'static str,
        reason: &'static str, detail: impl std::fmt::Display,
    ) {
        self.replay_findings.push(ReplayFinding { at, row, provider, reason, detail: detail.to_string() });
    }

    pub(in crate::gpu::native_frame) fn draw_batch_result(
        &mut self, api: &'static str, result: Result<(), ash::vk::Result>, recording: u64, offer: u64,
    ) -> Option<rdna::seal::Evaluation<'_, On>> {
        use ash::vk::Result as VkResult;
        use rdna::seal::{Evaluation, Input, Occurrence, Provenance};
        let run = self.sealed_run?;
        // The actual Vulkan result supplies the input class before the sealed
        // recorder predicate adopts it. The native arms still own every stop.
        let class = match result {
            Ok(()) => "VK_SUCCESS",
            Err(VkResult::ERROR_OUT_OF_HOST_MEMORY) => "VK_ERROR_OUT_OF_HOST_MEMORY",
            Err(VkResult::ERROR_OUT_OF_DEVICE_MEMORY) => "VK_ERROR_OUT_OF_DEVICE_MEMORY",
            Err(VkResult::ERROR_UNKNOWN) => "VK_ERROR_UNKNOWN",
            Err(VkResult::ERROR_VALIDATION_FAILED_EXT) => "VK_ERROR_VALIDATION_FAILED",
            Err(VkResult::ERROR_DEVICE_LOST) => "VK_ERROR_DEVICE_LOST",
            Err(_) => "unlisted_vk_result",
        };
        Some(Evaluation::begin(&mut self.sealed, || Input {
            row: DRAW_RECORDING_BATCH_ROW,
            scenario: api,
            class,
            occurrence: Occurrence { command: Unrun::NO_CMD, version: recording, generation: 0 },
            run,
            provenance: Provenance::Device { offer, observation: api },
            device_offer: offer,
            specialization: "replay_recorder_batch",
        }))
    }

    #[cfg(test)]
    pub(crate) fn seal_fixture() -> Self {
        Self { sealed_run: Some(rdna::seal::Run::Fixture), ..Self::default() }
    }

    #[cfg(test)]
    pub(crate) fn take_sealed(&mut self) -> rdna::seal::WitnessBatch {
        std::mem::take(&mut self.sealed)
    }

    pub(super) fn begin_range_seal(&mut self) {
        use std::sync::atomic::{AtomicU64, Ordering};
        // One immutable engine offer serves this process. Its allocation
        // identity is local to this run and never selects engine behavior.
        static NEXT_CAPTURE: AtomicU64 = AtomicU64::new(1);
        self.range_seal_capture = crate::gpu::offer::current().map(|offer| (
            NEXT_CAPTURE.fetch_add(1, Ordering::Relaxed),
            std::ptr::from_ref(offer) as usize as u64,
        ));
    }

    pub(crate) fn range_replay_identity(&self) -> Option<(u64, u64)> {
        self.range_seal_capture
    }

    pub(crate) fn append_range_batch(&mut self, batch: rdna::seal::WitnessBatch) {
        if batch.events().next().is_some() {
            self.range_call_batches.push(batch);
        }
    }

    pub(crate) fn range_call_scope(&self) -> Self {
        Self { range_seal_capture: self.range_seal_capture, ..Self::default() }
    }
    pub(in crate::gpu::native_frame) fn compute_evaluation(
        &mut self, at: At, epoch: u64, row: rdna::seal::RowKey<'static>,
    ) -> rdna::seal::Evaluation<'_, On> {
        self.compute_evaluation_for(at, epoch, row, rdna::seal::Provenance::Exact {
            facts: "values used by the ordered replay dispatch",
        }, 0)
    }

    pub(in crate::gpu::native_frame) fn compute_device_evaluation(
        &mut self, at: At, epoch: u64, row: rdna::seal::RowKey<'static>,
    ) -> rdna::seal::Evaluation<'_, On> {
        let offer = crate::gpu::offer::current()
            .map(|offer| u64::from(offer.report.limits.max_uniform_buffer_range)).unwrap_or(0);
        self.compute_evaluation_for(at, epoch, row, rdna::seal::Provenance::Device {
            offer, observation: "recording on the replay device",
        }, offer)
    }

    fn compute_evaluation_for(
        &mut self, at: At, epoch: u64, row: rdna::seal::RowKey<'static>,
        provenance: rdna::seal::Provenance, device_offer: u64,
    ) -> rdna::seal::Evaluation<'_, On> {
        use rdna::seal::{Evaluation, Input, Occurrence};
        let run = self.compute_run();
        Evaluation::begin(&mut self.sealed, || Input {
            row,
            scenario: "dispatch",
            class: "input",
            occurrence: Occurrence { command: at.cmd(), version: epoch, generation: at.submit },
            run,
            provenance,
            device_offer,
            specialization: "native compute",
        })
    }

    pub(in crate::gpu::native_frame) fn compute_plan_evaluations(
        &mut self, at: At, epoch: u64, row: rdna::seal::RowKey<'static>,
    ) -> (Evaluation<'_, On>, crate::gpu::native_frame::fixcompc::Trace<'_, On>) {
        let run = self.compute_run();
        let proof = crate::gpu::native_frame::fixcompc::Trace::new(
            &mut self.fill_program_sealed, run, Some(at), self.fixcompc_offer,
        );
        let plan = Evaluation::begin(&mut self.sealed, || Input {
            row,
            scenario: "dispatch",
            class: "input",
            occurrence: rdna::seal::Occurrence { command: at.cmd(), version: epoch, generation: at.submit },
            run,
            provenance: rdna::seal::Provenance::Exact { facts: "native plan inputs" },
            device_offer: self.fixcompc_offer,
            specialization: "native compute",
        });
        (plan, proof)
    }

    pub(in crate::gpu::native_frame) fn take_compute_overwrite_request(
        &mut self, at: At, epoch: u64, row: rdna::seal::RowKey<'static>, stage: &'static str,
    ) -> (WitnessBatch, Input) {
        let input = Input {
            row, scenario: "overwrite-refill", class: stage,
            occurrence: rdna::seal::Occurrence { command: at.cmd(), version: epoch, generation: at.submit },
            run: self.compute_run(),
            provenance: rdna::seal::Provenance::Exact { facts: "storage view and current image refill debt" },
            device_offer: self.fixcompc_offer,
            specialization: stage,
        };
        (std::mem::take(&mut self.overwrite_requests), input)
    }

    pub(in crate::gpu::native_frame) fn restore_compute_overwrite_request(&mut self, batch: WitnessBatch) {
        self.overwrite_requests = batch;
    }

    pub(in crate::gpu::native_frame) fn compute_partition(
        &mut self, row: rdna::seal::RowKey<'static>, class: &'static str,
    ) {
        self.compute_shadows.partition(rdna::seal::PartitionVisit {
            row, class, kind: "compute input partition",
        });
    }

    pub(in crate::gpu::native_frame) fn compute_estimate(
        &mut self, row: rdna::seal::RowKey<'static>, pass: bool, premises: &'static str,
    ) {
        self.compute_shadows.estimate(rdna::seal::Estimate {
            row, premises,
            outcome: if pass { rdna::seal::Outcome::Pass } else { rdna::seal::Outcome::Fail },
        });
    }

    #[cfg(test)]
    pub(crate) fn last_target_event(&self, row: rdna::seal::RowKey<'static>) -> Option<(&'static str, rdna::seal::Input)> {
        let (_, batch) = self.target_sealed.iter().find(|(held, _)| *held == row)?;
        batch.as_ref()?.events().filter(|(_, _, input)| input.row == row)
            .max_by_key(|(_, sequence, _)| *sequence)
            .map(|(witness, _, input)| (witness.branch(), input.clone()))
    }

    #[cfg(test)]
    pub(crate) fn take_target_sealed(&mut self) -> Vec<rdna::seal::WitnessBatch> {
        let mut batches: Vec<_> = std::mem::take(&mut self.target_sealed).into_iter()
            .map(|(_, batch)| batch.expect("target evaluations complete")).collect();
        batches.push(self.take_sealed());
        batches
    }

    #[cfg(test)]
    pub(in crate::gpu::native_frame) fn native_outcomes(
        &self, rule: Rule, part: u8,
    ) -> impl Iterator<Item = Outcome> + '_ {
        self.checks.values().flatten().filter(move |visit| visit.native_predicate
            && visit.rule == rule && visit.part == part).map(|visit| visit.outcome)
    }

    #[cfg(test)]
    pub(in crate::gpu::native_frame) fn survey_outcomes(
        &self, rule: Rule, part: u8,
    ) -> impl Iterator<Item = Outcome> + '_ {
        self.checks.values().flatten().filter(move |visit| !visit.native_predicate
            && visit.rule == rule && visit.part == part).map(|visit| visit.outcome)
    }

    #[cfg(test)]
    pub(crate) fn shader_test_rows(&self, at: At, rule: wiftrans::Check) -> impl Iterator<Item = (u8, Outcome, bool)> + '_ {
        self.checks.get(&at).into_iter().flatten().filter_map(move |row| {
            (row.rule == Rule::WifTrans(rule)).then_some((row.part, row.outcome, row.guard != Default::default()))
        })
    }

    fn finish_shader_probes(&mut self) {
        let queue = std::mem::take(&mut self.shader_probes);
        self.private_shader_cost = queue.finish(self.fenced, self);
    }

    pub(crate) fn take_writer_source(&mut self, at: At) -> Option<super::writer_log::Origin> {
        self.writer_source.take().and_then(|(owner, origin)| (at == owner).then_some(origin))
    }

    pub(crate) fn writer_owner(&self, at: At) -> Option<super::writer_log::WriterOwner> {
        self.packets.get(&at).map(|packet| super::writer_log::WriterOwner { at, opcode: packet.opcode })
    }

    pub(crate) fn writer_predication(&self, at: At) -> super::writer_log::Predication {
        use super::writer_log::Predication;
        match self.packets.get(&at) {
            Some(packet) if packet.predicated => Predication::Unproved,
            Some(_) => Predication::Unconditional,
            None => Predication::Unknown,
        }
    }

    pub(crate) fn packet(&mut self, at: At, opcode: u32, header: u32, words: u64, predicated: bool) {
        let previous = self.packets.insert(at, Packet { opcode, header, words, predicated, end: None });
        debug_assert!(previous.is_none());
        let min = u64::from(crate::gpu::native_frame::pm4_min::PAYLOAD_MIN[opcode as usize & 255]);
        let outcome = if min == 0 { Outcome::NotApplicable("no_table_minimum") }
            else { Outcome::Exact(crate::gpu::native_frame::pm4_min::payload_fits(opcode, words)) };
        self.check(at, Rule::PacketLength, 0, outcome, Some(min));
    }

    pub(crate) fn packet_end(&mut self, at: At, flow: Flow, private_opcode: Option<u32>) {
        if let Some(packet) = self.packets.get_mut(&at) {
            packet.end = Some((flow, private_opcode));
        }
    }

    pub(crate) fn tail(&mut self, at: At, end: Option<u128>, cause: &'static str) {
        self.tails.insert((at, end, cause));
    }

    pub(in crate::gpu::native_frame) fn start_fixcompc_capture(&mut self) {
        use std::sync::atomic::{AtomicU64, Ordering};
        static CAPTURE: AtomicU64 = AtomicU64::new(1);
        self.native_seal_capture = Some(CAPTURE.fetch_add(1, Ordering::Relaxed));
        self.fixcompc_offer = crate::gpu::native_frame::fixcompc::device_offer();
    }

    #[cfg(test)]
    pub(in crate::gpu::native_frame::issue) fn prepare_fixcompc_fixture_offer(&mut self) {
        self.fixcompc_offer = crate::gpu::native_frame::fixcompc::device_offer();
    }

    pub(in crate::gpu::native_frame) fn fixcompc_trace(
        &mut self, at: Option<At>,
    ) -> crate::gpu::native_frame::fixcompc::Trace<'_, On> {
        let run = self.compute_run();
        crate::gpu::native_frame::fixcompc::Trace::new(&mut self.sealed, run, at, self.fixcompc_offer)
    }

    pub(in crate::gpu::native_frame::issue) fn fixcompc_trace_in<'a>(
        &self, batch: &'a mut WitnessBatch, at: At,
    ) -> crate::gpu::native_frame::fixcompc::Trace<'a, On> {
        crate::gpu::native_frame::fixcompc::Trace::new(batch, self.compute_run(), Some(at), self.fixcompc_offer)
    }

    fn compute_run(&self) -> rdna::seal::Run {
        self.native_seal_capture.map_or(rdna::seal::Run::Fixture, |capture| rdna::seal::Run::Replay { capture })
    }

    pub(in crate::gpu::native_frame::issue) fn fixcompc_note_cp(&mut self, recording: u64, at: At) {
        if self.fixcompc_completion.is_none_or(|(previous, _)| recording != previous) {
            self.fixcompc_completion = Some((recording, at));
        }
    }

    pub(in crate::gpu::native_frame::issue) fn fixcompc_pending_cp(&mut self, recording: u64) -> Option<At> {
        self.fixcompc_completion.take().and_then(|(epoch, at)| (epoch == recording).then_some(at))
    }

    #[cfg(test)]
    pub(in crate::gpu::native_frame::issue) fn take_fixcompc_fixture_events(&mut self) -> rdna::seal::WitnessBatch {
        std::mem::take(&mut self.sealed)
    }

    /// Defer completion to the same native fence the recorded operation uses.
    pub(crate) fn cp_completion(&mut self, at: At, outcome: Outcome) {
        let visits = self.checks.entry(at).or_default();
        if outcome == Outcome::Unresolved("cp_completion_pending") {
            self.cp_completion.push((at, visits.len()));
        }
        visits.push(Check {
            range_guard: None, assumption: None, site: None, range_native: None,
            predicate: None, translation_native: None, compute_native: None, image_native: None, native: None, records: None,
            rule: wifcomp::Check::CpCompletion.rule(), part: 0, outcome, value: None,
            reason: None, guard: Default::default(), native_copy_predicate: false, blockers: Vec::new(),
            #[cfg(test)]
            native_predicate: false,
        });
    }

    pub(crate) fn cp_fence(&mut self, result: Result<(), &'static str>) {
        self.finish_cp_fence(result, None);
    }

    pub(in crate::gpu::native_frame::issue) fn cp_native_fence(&mut self, result: Result<(), &'static str>, predicate: wifcomp::NativePredicate) {
        self.finish_cp_fence(result, Some(predicate));
    }

    fn finish_cp_fence(&mut self, result: Result<(), &'static str>, _: Option<wifcomp::NativePredicate>) {
        for (at, index) in self.cp_completion.drain(..) {
            let visit = &mut self.checks.get_mut(&at).expect("CP visits retained")[index];
            visit.outcome = result.map_or_else(Outcome::Unresolved, |()| Outcome::Exact(true));
        }
    }

    pub(crate) fn cp_readback_fence(
        &mut self, at: At, route: wifcomp::Check, result: Result<(), &'static str>,
    ) {
        self.cp_fence(result);
        if route == wifcomp::Check::WatchdogFence {
            self.native_result(at, route.rule(), 0, &result);
        } else {
            self.check(at, route.rule(), 0, result.map_or_else(Outcome::Unresolved, |()| Outcome::Exact(true)), None);
        }
    }

    pub(in crate::gpu::native_frame::issue) fn cp_native_readback_fence(
        &mut self, at: At, route: wifcomp::Check, result: Result<(), &'static str>, predicate: wifcomp::NativePredicate,
    ) {
        self.cp_native_fence(result, predicate);
        self.native_receipt(at, route.rule(), 0, result.map_or_else(Outcome::Unresolved, |()| Outcome::Exact(true)),
            None, result.err(), predicate);
    }

    pub(in crate::gpu::native_frame) fn table_refusal(&mut self, queue: u32, seq: u32, refusal: crate::gpu::native_frame::ring::TableRefusal) {
        self.table_refusals.entry((queue, u64::from(seq))).or_default().push(refusal);
    }

    pub(in crate::gpu::native_frame) fn table_probe_wanted(&self) -> bool {
        self.table_probes.can_enqueue()
    }

    pub(in crate::gpu::native_frame) fn enqueue_table_probe(&mut self, at: At, result: Result<wifrange::table_probe::Job, &'static str>) {
        if let Err(why) = result {
            self.table_probe_unavailable(at, why);
        }
        self.table_probes.enqueue(at, result);
    }

    pub(in crate::gpu::native_frame) fn table_slot_domain(&mut self, at: At, resource: usize, outcome: Outcome) {
        self.table_slots_observed.insert((at, resource));
        self.checks.entry(at).or_default().push(Check {
            rule: Rule::Range(wifrange::RangeRule::TableNullSelected), part: 2, outcome,
            value: None, reason: Some("table_slot_domain"), guard: Default::default(), range_guard: None, assumption: None,
            site: Some(wifrange::Site { stage: "compute", resource: Some(resource), row: None, predicate: None }),
            range_native: None, predicate: None, translation_native: None, compute_native: None, image_native: None, native: None, records: None, native_copy_predicate: false, #[cfg(test)] native_predicate: false, blockers: Vec::new(),
        });
    }

    fn table_probe_unavailable(&mut self, at: At, why: &'static str) {
        self.events.insert(format!("table_slot_probe q{} #{} {why}", at.queue, at.seq));
    }

    fn table_probe_complete(&mut self, at: At, resource: usize) {
        if let Some(checks) = self.checks.get_mut(&at) {
            checks.retain(|check| !(check.rule == Rule::Range(wifrange::RangeRule::TableNullSelected)
                && check.part == 2 && check.site.is_some_and(|site| site.stage == "compute" && site.resource == Some(resource))));
        }
    }

    fn table_slot_fallbacks(&mut self) {
        use wifrange::{RangeRule, selection::Domain};
        for (&at, checks) in &mut self.checks {
            let mut unresolved = BTreeMap::new();
            for check in checks.iter() {
                let Some(site) = check.site else { continue };
                if check.rule != Rule::Range(RangeRule::TableSelection) || check.part != 0 {
                    continue;
                }
                let Some(resource) = site.resource else { continue };
                if site.stage == "compute" && self.table_slots_observed.contains(&(at, resource)) {
                    continue;
                }
                let domain = unresolved.entry((site.stage, resource)).or_insert_with(Domain::default);
                match check.outcome {
                    Outcome::Finite { pass_bits: 0, .. } => domain.known(0),
                    _ => domain.unproved(),
                }
            }
            for ((stage, resource), domain) in unresolved {
                checks.push(Check {
                    rule: Rule::Range(RangeRule::TableNullSelected), part: 2, outcome: domain.outcome(),
                    value: None, reason: Some("table_slot_domain"), guard: Default::default(), range_guard: None, assumption: None,
                    site: Some(wifrange::Site { stage, resource: Some(resource), row: None, predicate: None }),
                    range_native: None, predicate: None, translation_native: None, compute_native: None, image_native: None, native: None, records: None, native_copy_predicate: false, #[cfg(test)] native_predicate: false, blockers: Vec::new(),
                });
            }
        }
    }

    pub(crate) fn append_range_checks(&mut self, at: At, mut source: Scope) {
        if let Some(mut checks) = source.checks.remove(&at) {
            self.checks.entry(at).or_default().append(&mut checks);
        }
        self.append_range_batch(source.sealed);
        self.range_call_batches.append(&mut source.range_call_batches);
        self.range_expected.append(&mut source.range_expected);
        self.replay_findings.append(&mut source.replay_findings);
    }

    pub(crate) fn fence(&mut self) {
        use crate::gpu::native_frame::ring::TableRefusal;
        self.fenced = true;
        crate::gpu::native_frame::stagedecode::writer_seal::finish(self, self.shader_checks.seal_run());
        let mut shader_probe = std::mem::take(&mut self.shader_probe);
        shader_probe.after_fence(self);
        self.shader_probe = shader_probe;
        self.table_slot_fallbacks();
        if !self.table_refusals.is_empty() {
            // The shader ring carries the queue and sequence but no producer
            // PC or table binding. Record a command-level fact only.
            let mut refusals = std::mem::take(&mut self.table_refusals);
            for (&at, _) in &self.packets {
                if let Some(entries) = refusals.remove(&(at.queue, at.seq)) {
                    let checks = self.checks.entry(at).or_default();
                    use wifrange::RangeRule::{TableIndexRejected, TableNullSelected};
                    let mut visit = |rule, part, outcome, value| checks.push(Check {
                        rule: Rule::Range(rule), part, outcome, value, reason: None,
                        guard: Default::default(), range_guard: None, assumption: None, site: None,
                        range_native: None, predicate: None, translation_native: None, compute_native: None, image_native: None, native: None, records: None, native_copy_predicate: false, #[cfg(test)] native_predicate: false, blockers: Vec::new(),
                    });
                    for entry in entries {
                        match entry {
                            TableRefusal::Index(index) =>
                                visit(TableIndexRejected, 0, Outcome::Exact(false), Some(index)),
                            TableRefusal::Null(index) => {
                                // table_entry emits the null event only under
                                // in_range && entry == 0 && active.
                                visit(TableNullSelected, 0, Outcome::Exact(false), Some(index.into()));
                                visit(TableIndexRejected, 1, Outcome::Exact(true), Some(index.into()));
                            }
                        }
                    }

                }
            }
            for ((queue, seq), _) in refusals {
                self.events.insert(format!("table_selection_packet_unattributed q{queue} #{seq}"));
            }
        }
        for snapshot in std::mem::take(&mut self.draw_snapshots) {
            snapshot.finish(self);
        }
        for snap in std::mem::take(&mut self.snapshots) {
            let Some(words) = self.transfer.as_ref().and_then(|b| b.words_after_fence(snap.slot)) else {
                self.check(snap.at, Rule::ArgumentSnapshot, 0, Outcome::Unresolved("snapshot_completion_missing"), None);
                continue;
            };
            let words = if let Some(view) = &snap.writers {
                match crate::gpu::native_frame::compute::indirect_seal::snapshot(
                    self, snap.at, snap.range, snap.facts.epoch, view, words,
                ) {
                    Ok((words, writers)) => {
                        self.events.insert(format!("argument_snapshot at={:?} writers={writers:?}", snap.at));
                        words
                    }
                    Err(reason) => {
                        self.native(snap.at, Rule::ArgumentSnapshot, 0,
                            Outcome::Tainted { pass: false, source: "ordered_argument_snapshot" },
                            Some(snap.facts.epoch), Some(reason));
                        continue;
                    }
                }
            } else if self.native_seal_capture.is_some() {
                self.check(snap.at, Rule::ArgumentSnapshot, 0, Outcome::Unresolved("writer_unrecorded"), None);
                continue;
            } else {
                words
            };
            self.native(snap.at, Rule::ArgumentSnapshot, 0,
                Outcome::Tainted { pass: true, source: "ordered_argument_snapshot" }, Some(snap.facts.epoch), None);
            if snap.facts.start.iter().flatten().any(|&start| !crate::gpu::native_frame::compute::indirect_axis_at_origin(start)) {
                continue;
            }
            let checks = self.checks.entry(snap.at).or_default();
            for (axis, word) in words.into_iter().enumerate() {
                let out = indirect_group_outcome(Some(word), (u32::MAX, word),
                    snap.facts.threads, snap.facts.local[axis], snap.facts.max_groups[axis]);
                if let Outcome::Exact(pass) = out {
                    let mut blockers = checks.iter().find(|check| check.rule == Rule::IndirectGroups && check.part == axis as u8)
                        .map_or_else(Vec::new, |check| check.blockers.clone());
                    blockers.push(Blocker {
                        source: "observed_versioned_buffer", writer: None, base: snap.range.base + 4 * axis as u64,
                        len: 4, epoch: snap.facts.epoch,
                    });
                    let mut visit = Check::from_predicate(Rule::IndirectGroups, axis as u8,
                        Outcome::Tainted { pass, source: "versioned_indirect_argument" }, Some(u64::from(word)), None, blockers);
                    if snap.facts.start.contains(&None) {
                        visit.guard = self.guards.conjoin("indirect_start_is_zero", visit.guard);
                    }
                    checks.push(visit);
                }
            }
        }
    }

    pub(crate) fn snapshot(
        &mut self, at: At, range: GuestRange, facts: Indirect, source: Result<BufRef, &'static str>, recorder: &dyn Recorder,
        writers: Option<super::WriterView>,
    ) {
        let recorded = self.record_snapshot(at, range, facts, source, recorder, writers);
        if let Err(reason) = recorded {
            self.native(at, Rule::ArgumentSnapshot, 0,
                Outcome::Tainted { pass: false, source: "ordered_argument_snapshot" }, Some(facts.epoch), Some(reason));
        }
    }

    fn record_snapshot(
        &mut self, at: At, range: GuestRange, facts: Indirect, source: Result<BufRef, &'static str>, recorder: &dyn Recorder,
        writers: Option<super::WriterView>,
    ) -> Result<(), &'static str> {
        let slot = self.record_argument_transfer(source?, recorder)?;
        self.snapshots.push(Snapshot { at, range, facts, slot, writers });
        Ok(())
    }

    fn record_argument_transfer(&mut self, src: BufRef, recorder: &dyn Recorder) -> Result<usize, &'static str> {
        let cmd = recorder.what_if_transfer_cmd().ok_or("snapshot_recorder_unavailable")?;
        let recording = recorder.recording();
        let slot = self.transfer_budget.reserve(recording)?;
        if let Some(why) = self.transfer_unavailable {
            return Err(why);
        }
        if self.transfer.is_none() {
            match transfer::Buffer::new() {
                Ok(buf) => self.transfer = Some(buf),
                Err(why) => {
                    self.transfer_unavailable = Some(why);
                    return Err(why);
                }
            }
        }
        self.transfer.as_ref().expect("allocated snapshot buffer").record(cmd, src, slot);
        self.transfer_budget.recorded();
        Ok(slot)
    }

    pub(crate) fn check(&mut self, at: At, rule: Rule, part: u8, outcome: Outcome, value: Option<u64>) {
        self.named(at, rule, part, outcome, value, None);
    }

    #[track_caller]
    pub(crate) fn predicate_check(&mut self, at: At, rule: Rule, part: u8, outcome: Outcome,
        value: Option<u64>, predicate: &'static str,
    ) {
        self.checks.entry(at).or_default().push(Check { rule, part, outcome, value, reason: None,
            guard: Default::default(), range_guard: None, assumption: None, site: None, range_native: Some(NativePredicate::here(predicate)), predicate: None, translation_native: None, compute_native: None, image_native: None, native: None, records: None, native_copy_predicate: false, #[cfg(test)] native_predicate: false, blockers: Vec::new() });
    }

    pub(crate) fn named(&mut self, at: At, rule: Rule, part: u8, outcome: Outcome, value: Option<u64>, reason: Option<&'static str>) {
        self.checks.entry(at).or_default().push(Check {
            range_guard: None, assumption: None, site: None, range_native: None,
            rule, part, outcome, value, reason, guard: Default::default(), predicate: None, translation_native: None, compute_native: None, image_native: None, native: None, records: None, native_copy_predicate: false, blockers: Vec::new(),
            #[cfg(test)]
            native_predicate: false,
        });
    }

    pub(crate) fn native(
        &mut self, at: At, rule: Rule, part: u8, outcome: Outcome, value: Option<u64>,
        reason: Option<&'static str>,
    ) {
        self.checks.entry(at).or_default().push(Check::from_predicate(rule, part, outcome, value, reason, Vec::new()));
    }

    pub(crate) fn native_result<T>(
        &mut self, at: At, rule: Rule, part: u8, result: &Result<T, &'static str>,
    ) {
        self.native(at, rule, part, Outcome::Exact(result.is_ok()), None, result.as_ref().err().copied());
    }

    pub(crate) fn native_receipt(
        &mut self, at: At, rule: Rule, part: u8, outcome: Outcome, value: Option<u64>,
        reason: Option<&'static str>, _: wifcomp::NativePredicate,
    ) {
        self.named(at, rule, part, outcome, value, reason);
    }

    pub(crate) fn guarded(&mut self, at: At, guard: &'static str, visit: impl FnOnce(&mut Scope)) {
        let start = self.checks.get(&at).map_or(0, Vec::len);
        visit(self);
        if let Some(checks) = self.checks.get_mut(&at) {
            for check in &mut checks[start..] {
                check.guard = self.guards.conjoin(guard, check.guard);
            }
        }
    }

    pub(crate) fn result(&mut self, at: At, rule: Rule, part: u8, result: Result<(), &'static str>) {
        self.named(at, rule, part, Outcome::Exact(result.is_ok()), None, result.err());
    }

    pub(crate) fn indirect(&mut self, at: At, range: GuestRange, unrun: &Unrun, facts: Indirect) {
        self.early_indirect.remove(&at);
        self.evaluate_indirect(at, range, Some(unrun), facts);
    }

    pub(crate) fn early_indirect(&mut self, at: At, range: GuestRange, facts: Indirect) {
        self.early_indirect.insert(at, (range, facts));
    }

    fn evaluate_indirect(&mut self, at: At, range: GuestRange, unrun: Option<&Unrun>, facts: Indirect) {
        // Capture producer occurrences before the consumer can record its own writes.
        let writer_blockers = unrun.map_or_else(Vec::new, |unrun| {
            let end = range.base + range.len;
            let mut set = BTreeSet::new();
            for &(base, limit, writer, _) in &unrun.log {
                if base < end && range.base < limit {
                    let lo = base.max(range.base);
                    set.insert(Blocker {
                        source: "unrun_writer",
                        writer: (writer != Unrun::NO_CMD).then_some(writer),
                        base: lo, len: end.min(limit) - lo, epoch: facts.epoch,
                    });
                }
            }
            if unrun.unknown != 0 {
                for &writer in &unrun.unknown_cmds {
                    set.insert(Blocker { source: "writer_extent_unknown", writer: Some(writer), base: range.base, len: range.len, epoch: facts.epoch });
                }
                if unrun.unknown > unrun.unknown_cmds.len() as u64 {
                    set.insert(Blocker { source: "writer_log_incomplete", writer: None, base: range.base, len: range.len, epoch: facts.epoch });
                }
            }
            set.into_iter().collect::<Vec<_>>()
        });
        let writer = unrun.map_or(Outcome::Unresolved("packet_refused_before_argument_read"), |book| Outcome::Exact(!book.covers(range)));
        let checks = self.checks.entry(at).or_default();
        checks.push(Check::from_predicate(Rule::ArgumentWriter, 0, writer, None, None, writer_blockers.clone()));
        for (axis, start) in facts.start.into_iter().enumerate() {
            checks.push(Check::from_predicate(
                Rule::DispatchStart, axis as u8,
                start.map_or(Outcome::Interval { pass_through: 0 }, |n| Outcome::Exact(crate::gpu::native_frame::compute::indirect_axis_at_origin(n))),
                start.map(u64::from), None, Vec::new(),
            ));
        }
        checks.push(Check {
            rule: Rule::DispatchStart, part: 3, outcome: wiftrans::indirect_start_domain(facts.start),
            value: None, reason: Some("native_indirect_start_domain"), guard: Default::default(),
            predicate: None, translation_native: None, compute_native: None, image_native: None,
            native: None, records: None, native_copy_predicate: false, range_guard: None,
            assumption: None, site: None, range_native: None, blockers: Vec::new(),
            #[cfg(test)]
            native_predicate: false,
        });
        // The argument job checks every dimension even when a different dimension is zero.
        // The zero work predicate is separate from the argument job's validity predicates.
        let zero = if facts.values.contains(&Some(0)) {
            Outcome::Selector { taken: true, route: "zero_work" }
        } else if facts.values.into_iter().zip(facts.partial).all(|(value, (_, known_value))| value.unwrap_or(known_value) != 0) {
            Outcome::Selector { taken: false, route: "zero_work" }
        } else {
            Outcome::ZeroDepends
        };
        checks.push(Check {
            range_guard: None, assumption: None, site: None, range_native: None,
            rule: Rule::DispatchZero, part: 0, outcome: zero, value: None, reason: None, guard: Default::default(), predicate: None, translation_native: None, compute_native: None, image_native: None, native: None, records: None, native_copy_predicate: false, blockers: Vec::new(),
            #[cfg(test)]
            native_predicate: false,
        });
        for axis in 0..3 {
            let value = facts.values[axis];
            let span = GuestRange { base: range.base + axis as u64 * 4, len: 4 };
            let mut sources = Vec::new();
            if value.is_none() {
                sources.extend(writer_blockers.iter().filter_map(|blocker| {
                    let lo = blocker.base.max(span.base);
                    let hi = (blocker.base + blocker.len).min(span.base + span.len);
                    (lo < hi).then(|| Blocker { base: lo, len: hi - lo, ..*blocker })
                }));
                if sources.is_empty() {
                    sources.push(Blocker { source: "argument_version_unavailable", writer: None, base: span.base, len: 4, epoch: facts.epoch });
                }
            }
            let known_nonzero_start = facts.start.iter().flatten()
                .any(|&start| !crate::gpu::native_frame::compute::indirect_axis_at_origin(start));
            let start_guard = !known_nonzero_start && facts.start.contains(&None);
            let outcome = if known_nonzero_start {
                Outcome::NotApplicable("nonzero_start")
            } else {
                let outcome = indirect_group_outcome(value, facts.partial[axis], facts.threads, facts.local[axis], facts.max_groups[axis]);
                match (outcome, start_guard) {
                    (Outcome::Exact(pass), true) => Outcome::Assumed { pass, proof: "indirect_start_is_zero" },
                    _ => outcome,
                }
            };
            let mut visit = Check::from_predicate(Rule::IndirectGroups, axis as u8, outcome, value.map(u64::from), None, sources);
            if start_guard && !matches!(outcome, Outcome::Assumed { .. }) {
                visit.guard = self.guards.conjoin("indirect_start_is_zero", visit.guard);
            }
            checks.push(visit);
        }
    }

    fn canonical(&mut self, frame: &Frame) {
        self.finish_image_visits(frame);
        for (at, (range, facts)) in std::mem::take(&mut self.early_indirect) {
            self.guarded(at, "indirect_launch_reaches_arguments", |shadow| shadow.evaluate_indirect(at, range, None, facts));
        }
        self.events.extend(frame.events.iter().cloned());
        for row in &frame.rows {
            let textures = row.evidence.pending_images.keys().filter_map(|(work, _)| match work {
                super::ImageWork::Texture(words, _) => Some(*words),
                _ => None,
            }).collect::<BTreeSet<_>>();
            for words in textures {
                let selectors = std::array::from_fn(|channel| Some(((words[3] >> (3 * channel)) & 7) as u16));
                crate::gpu::native_frame::images::what_if_components(self, row.at, selectors);
            }
            use crate::gpu::native_frame::bindless;
            let registration = [
                (bindless::KIND_UNSUPPORTED, wifrange::RangeRule::RegisterKind),
                (bindless::BINDING_DIFFERS, wifrange::RangeRule::RegisterKind),
                (bindless::ARRAY_FULL, wifrange::RangeRule::RegisterAllocation),
                (bindless::KEY_TABLE_FULL, wifrange::RangeRule::RegisterAllocation),
                (bindless::WRITE_FAILED, wifrange::RangeRule::RegisterAllocation),
                (bindless::UNAVAILABLE, wifrange::RangeRule::RegisterAllocation),
            ];
            if let Some((reason, rule)) = registration.into_iter().find(|(name, _)| Some(*name) == row.first.as_deref()) {
                // The canonical outcome gives the refusal, without a binding ID.
                self.named(row.at, Rule::Range(rule), 0, Outcome::Exact(false), None, Some(reason));
            }
            self.canonical.insert(row.at, (row.verdict, row.first.clone()));
            if row.evidence.strict.contains_key("writer_ambiguous") || row.evidence.unknown.contains("writer_ambiguous") {
                self.replay_finding(row.at, None, "ordered_replay_writer", "writer_ambiguous",
                    format_args!("packet={:#x} submit={}", row.at.packet, row.at.submit));
            }
            let blocked = self.residual.entry(row.at).or_default();
            for name in &row.evidence.unknown {
                if &**name != "indirect_args_words"
                    || !self.checks.get(&row.at).is_some_and(|checks| checks.iter().any(|check| check.rule == Rule::IndirectGroups)) {
                    blocked.insert(name.to_string());
                }
            }
            blocked.extend(row.evidence.pending_images.iter().map(|((work, check), n)| format!("image_pending:{work:?}:{check:?}:{n}")));
            if row.evidence.strict.values().any(|failure| failure.missing_writer) {
                blocked.insert("writer_identity_unavailable".to_owned());
            }
        }
    }

    fn report_replay_seals(&self, frame: usize, text: &mut String, spill: Option<&mut crate::seal_audit::spill::Spill>) {
        if self.sealed_capture.is_none() {
            return;
        }
        let _ = writeln!(text, "# SEALED REPLAY frame={frame} fenced={}", self.fenced);
        let registry = match replay::registry() {
            Ok(registry) => registry,
            Err(reason) => {
                let _ = writeln!(text, "seal_replay_failed={reason:?}");
                return;
            }
        };
        let mut audit = replay::Frame::new(registry, &self.range_expected);
        audit.set_spill(spill);
        audit.batch("native_command", &self.sealed, |input| self.translation_seal.specialization(input), text);
        for batch in self.translation_seal.adopted_batches() {
            audit.batch("native_shader_translation", batch, |input| self.translation_seal.specialization(input), text);
        }
        for adopted in &self.sealed_translations {
            adopted.feed_replay(&mut audit, None, text);
        }
        self.translation_selections.feed_replay(&mut audit, text);
        for batch in self.image_witness_batches().skip(1) {
            audit.batch("native_image_or_fence", batch, |_| None, text);
        }
        for batch in &self.range_call_batches {
            audit.batch("native_range_operand", batch, |_| None, text);
        }
        for (provider, batch) in [
            ("native_fill_program", &self.fill_program_sealed),
            ("native_compute_overwrite", &self.overwrite_requests),
            ("device_initialization", &self.device_seal),
        ] {
            audit.batch(provider, batch, |_| None, text);
        }
        for batch in &self.cp_seal_batches {
            audit.batch("native_cp_queue", batch, |_| None, text);
        }
        for finding in &self.replay_findings {
            audit.finding(finding.provider, finding.row, finding.at.cmd(), finding.reason,
                format_args!("queue={} seq={} submit={} {}", finding.at.queue, finding.at.seq, finding.at.submit, finding.detail), text);
        }
        let rows: Vec<_> = registry.rows().collect();
        let mut live_only = wifcomp::live_only_proofs(&rows);
        live_only.extend(crate::gpu::native_frame::reader::replay_live_only_proofs());
        let domains = [crate::gpu::native_frame::stagedecode::census_domain_proof()];
        let live_only_branches = [crate::gpu::native_frame::images::DEVICE_VIEW_LIVE_ONLY];
        let proofs = seal_audit::Proofs { live_only: &live_only, domains: &domains, live_only_branches: &live_only_branches,
            ..seal_audit::Proofs::default() };
        audit.finish(&proofs, text);
    }

    #[cfg(test)]
    fn report(self, frame: usize, text: &mut String, totals: &mut Summary) {
        self.report_spilled(frame, text, totals, None)
    }

    fn report_spilled(mut self, frame: usize, text: &mut String, totals: &mut Summary, mut spill: Option<&mut crate::seal_audit::spill::Spill>) {
        let _ = writeln!(text, "# WHATIF v1 frame={frame} fence={}", if self.fenced { "complete" } else { "unobserved" });
        self.report_replay_seals(frame, text, spill.as_deref_mut());
        translation_seal::report(&self.sealed, text);
        for adopted in &self.sealed_translations {
            translation_seal::report_adopted(adopted, text);
        }
        self.translation_selections.report(text);
        self.translation_shadows.report(text);
        self.shader_probe.report(text);
        self.translation_seal.report(&self.sealed, text);
        for batch in self.image_witness_batches() {
            wifdraw::report_sealed_draw(batch, text);
        }
        let mut consumed = BTreeMap::new();
        for (witness, _, input) in std::iter::once(&self.sealed).chain(&self.range_call_batches).flat_map(|batch| batch.events()) {
            if wifrange::registered_event(witness, input) {
                *consumed.entry((input.row.owner, input.row.check, witness.branch(), witness.outcome())).or_insert(0usize) += 1;
            }
        }
        for ((owner, check, branch, outcome), occurrences) in consumed {
            let _ = writeln!(text, "seal owner={owner} check={check} branch={branch} outcome={outcome:?} occurrences={occurrences}");
        }
        let _ = writeln!(text, "compute_shadow estimates={} partitions={}",
            self.compute_shadows.estimates().len(), self.compute_shadows.partitions().len());
        wifcomp::report_replay(
            std::iter::once(&self.sealed)
                .chain([&self.fill_program_sealed, &self.overwrite_requests, &self.device_seal])
                .chain(&self.cp_seal_batches),
            self.compute_run(), text,
        );
        if let Some((capture, _)) = self.range_replay_identity() {
            text.push_str("# Range seal replay audit\n");
            match wifrange::audit_replay(capture, &self.range_expected,
                std::iter::once(&self.sealed).chain(&self.range_call_batches), self.shader_probe.seal_gaps())
            {
                Ok(audit) => text.push_str(&audit.report()),
                Err(name) => { let _ = writeln!(text, "range seal audit failed: {name}"); }
            }
        }
        let mut reverse = BTreeMap::<Blocker, Vec<(At, Rule, u8, usize)>>::new();
        let mut per_reason = BTreeMap::<&str, BTreeMap<At, u8>>::new();
        let mut templates = BTreeMap::<(Outcome, &str), usize>::new();
        let mut used = BTreeSet::new();
        let mut shader_visits = BTreeSet::new();
        let (mut classified, mut unresolved, image_open) = self.report_image_visits(text);
        if !self.draw_carry.is_empty() {
            self.draw_carry.sort_unstable_by_key(|c| (c.key, c.incarnation));
            let rule = wifdraw::CARRY;
            let _ = writeln!(text, "rule={} source={:?}", rule.id, rule.source);
            for carry in &self.draw_carry {
                let (base, level, layer) = carry.key;
                let cause = carry.verdict.err().unwrap_or("-");
                let candidate = if carry.verdict.is_ok() { "retained" } else { "discarded" };
                let _ = writeln!(text, "frame_visit={} base={base:#x} mip={level} layer={layer} incarnation={} mode=SURVEY candidate={candidate} reason={cause} writer={}", rule.id, carry.incarnation, carry.writer.unwrap_or("-"));
                unresolved += 1;
            }
        }
        let mut open = self.tails.len() + self.events.len() + image_open;
        let commands = self.packets.keys().chain(self.checks.keys()).chain(self.canonical.keys()).copied().collect::<BTreeSet<_>>();
        for at in &commands {
            let _ = write!(text, "command={} frame={frame} submit={} packet={:#x} id={}", Command(*at), at.submit, at.packet, at.cmd());
            if let Some(packet) = self.packets.get(at) {
                let _ = write!(text, " opcode={:#x} header={:#x} words={} predicated={}", packet.opcode, packet.header, packet.words, packet.predicated);
                if let Some((flow, private_opcode)) = packet.end {
                    let _ = write!(text, " reader_flow={flow:?} private_opcode={private_opcode:?}");
                }
            }
            if let Some((verdict, first)) = self.canonical.get(at) {
                let _ = write!(text, " verdict={verdict:?} first={first:?}");
            }
            text.push('\n');
            let mut occurrences = BTreeMap::new();
            for check in self.checks.get(at).into_iter().flatten() {
                used.insert(check.rule);
                let occurrence = occurrences.entry((check.rule, check.part, check.records)).or_insert(0usize);
                let (id, default_reason, _) = check.rule.metadata_with_draw(&self.draw_rules);
                let reason = check.reason.unwrap_or(default_reason);
                if let Rule::WifTrans(_) = check.rule {
                    shader_visits.insert((id, reason));
                }
                let executable = !check.records.is_some_and(wifdraw::RecordSet::not_selected);
                let category = category(check.outcome, check.guard != Default::default() || check.range_guard.is_some() || check.assumption.is_some());
                if executable && reason != "-" && let Some(category) = category {
                    *per_reason.entry(reason).or_default().entry(*at).or_default() |= category;
                }
                if matches!(check.outcome, Outcome::Residual(_) | Outcome::Unresolved(_) | Outcome::ProbeOverflow { .. }) { unresolved += 1; } else { classified += 1; }
                let size = templates.len();
                let template = *templates.entry((check.outcome, reason)).or_insert(size);
                let _ = write!(text, "check={id} part={} occurrence={} template={template}", check.part, *occurrence);
                if let (true, Some(class)) = (executable, category) {
                    let status = match class {
                        1 => "failing_now",
                        2 => "failing_after_assumptions",
                        4 => "value_dependent",
                        _ => "unresolved_or_tainted",
                    };
                    let _ = write!(text, " finding={status} reason={reason:?}");
                }
                if let Some(records) = check.records {
                    records.write_to(text);
                }
                if let Some(native) = check.native {
                    text.push_str(" survey_predicate=yes");
                    native.write_branch(text);
                }
                if let Some(native) = check.image_native {
                    let _ = write!(text, " native_predicate=1{}", native.branch_suffix());
                }
                match check.predicate {
                    Some(wifrange::PredicateVisit::Branch { id, edge }) => {
                        let _ = write!(text, " predicate={id} branch={}", edge.name());
                    }
                    Some(wifrange::PredicateVisit::StorageBinding { id, edge }) => {
                        let _ = write!(text, " predicate={id} branch={} binding=storage_buffer", edge.name());
                    }
                    Some(wifrange::PredicateVisit::Probe { id, edge }) => {
                        let _ = write!(text, " predicate={id} probe={}", edge.name());
                    }
                    Some(wifrange::PredicateVisit::Partition { id, proof }) => {
                        let _ = write!(text, " predicate={id} partition={proof}");
                    }
                    None => {}
                }
                if check.has_native_predicate() {
                    text.push_str(" native_predicate=true");
                    if let Some((predicate, branch, pass)) = check.decisive_branch() {
                        let _ = write!(text, " predicate={predicate} branch={branch} branch_pass={pass}");
                    }
                }
                if let Some(value) = check.value {
                    let _ = write!(text, " operand={value}");
                }
                if check.guard != Default::default() {
                    text.push_str(" applicability=");
                    for (i, guard) in self.guards.terms(check.guard).enumerate() {
                        if i != 0 { text.push_str("&&"); }
                        let _ = write!(text, "({guard})");
                    }
                }
                if let Some(site) = check.site {
                    if !site.stage.is_empty() { let _ = write!(text, " stage={}", site.stage); }
                    if let Some(resource) = site.resource { let _ = write!(text, " slot={resource}"); }
                    if let Some(row) = site.row { let _ = write!(text, " row={row}"); }
                }
                if let Some(predicate) = check.range_native {
                    let _ = write!(text, " predicate={} predicate_line={}", predicate.name, predicate.source.line());
                }
                if let Some(guard) = check.range_guard {
                    let _ = write!(text, " applicability={guard}");
                }
                if let Some(assumption) = check.assumption {
                    let _ = write!(text, " assumption={assumption}");
                }
                if !check.blockers.is_empty() {
                    text.push_str(" blockers=[");
                    for blocker in &check.blockers {
                        let _ = write!(text, "{};", DescribeBlocker(*blocker));
                        reverse.entry(*blocker).or_default().push((*at, check.rule, check.part, *occurrence));
                    }
                    text.push(']');
                }
                text.push('\n');
                *occurrence += 1;
            }
            for check in self.residual.get(at).into_iter().flatten() {
                let _ = writeln!(text, "check={check:?} mode=unvisited outcome=UNRESOLVED coverage=operands_or_evaluator_unavailable");
                unresolved += 1;
            }
            // Uncatalogued children can exist even after a successful command. A
            // missing visitor cannot manufacture a pass or a coverage denominator.
            let family = match self.packets.get(at).map(|p| p.opcode) {
                Some(crate::hle::libs::agc_cmd::op::DISPATCH_DIRECT | crate::hle::libs::agc_cmd::op::DISPATCH_INDIRECT) =>
                    "registers,program,translator,bindings,recording,device_use",
                _ => "reader_routes,registers,pipeline_state,images,bindings,recording",
            };
            let _ = writeln!(text, "subtree=UNRESOLVED families={family} coverage=inventory_open");
            open += 1;
        }
        self.game_memory.report(text);
        let range_rules = wifrange::RangeRule::ALL.iter().copied().map(Rule::Range).chain([Rule::TextureSelect]);
        let unvisited = range_rules.filter(|rule| !used.contains(rule)).map(|rule| rule.metadata().0).collect::<Vec<_>>();
        let count = wifrange::RangeRule::ALL.len() + 1;
        let _ = writeln!(text, "range_coverage rules={count} visited={} unvisited={}", count - unvisited.len(), unvisited.len());
        for rule in unvisited {
            let _ = writeln!(text, "range_unvisited={rule}");
        }
        for rule in used {
            let (id, _, source) = rule.metadata_with_draw(&self.draw_rules);
            if let Rule::WifTrans(wiftrans::Check::Rdna(site)) = rule {
                let _ = writeln!(text, "rule={id} stand_in={} source={source:?}", site.stand_in);
            } else {
                let _ = writeln!(text, "rule={id} source={source:?}");
            }
        }
        let mut choices = templates.into_iter().collect::<Vec<_>>();
        choices.sort_unstable_by_key(|(_, id)| *id);
        for ((outcome, reason), id) in choices {
            let _ = writeln!(text, "template={id} {}", template_for(outcome, reason));
        }
        for (blocker, waiters) in reverse {
            let _ = write!(text, "blocker={} waiters=[", DescribeBlocker(blocker));
            for (at, rule, part, occurrence) in waiters {
                let _ = write!(text, "{}/{}/{part}/{occurrence};", Command(at), rule.metadata_with_draw(&self.draw_rules).0);
            }
            text.push_str("]\n");
        }
        for (at, end, cause) in self.tails {
            if let Some(end) = end {
                let _ = writeln!(text, "stream_tail={} bytes=[{:#x},{end:#x}) outcome=UNRESOLVED cause={cause}", Command(at), at.packet);
            } else {
                let _ = writeln!(text, "stream_tail={} bytes=[{:#x},unknown) outcome=UNRESOLVED cause={cause}", Command(at), at.packet);
            }
            unresolved += 1;
            open += 1;
        }
        self.shader_checks.report(text);
        wiftrans::report_sealed(&self.sealed, text);
        wiftrans::coverage(&shader_visits, text);
        for cause in self.events {
            let _ = writeln!(text, "frame_event={cause:?} coverage=unattributed");
        }
        for (reason, commands) in per_reason {
            let counts = CategoryCounts::of(commands.into_values());
            counts.text(text, reason);
            totals.reasons.entry(reason.to_owned()).or_default().add(counts);
        }
        let _ = writeln!(text, "coverage catalog=imgsplit-52d2f53f/whatif-v1 expected=unknown classified={classified} unresolved={unresolved} open_subtrees={open} full_domain=no all_checks_accounted=no all_future_failures_bounded=no");
        let transfer_bytes = self.transfer_budget.recorded_count() * 12;
        let transfer_batches = self.transfer_budget.recording_count();
        let allocation = self.transfer.as_ref().map_or(0, |b| b.allocation);
        let _ = writeln!(text, "snapshot_cost copies={} payload_bytes={transfer_bytes} recordings={transfer_batches} allocation_bytes={allocation} additional_submits=0",
            self.transfer_budget.recorded_count());
        let cost = self.private_shader_cost;
        let _ = writeln!(text, "shader_probe_cost jobs={} submits={} invocations={} vertex_requests={} pixel_requests={} bytes={} elapsed_us={}",
            cost.jobs, cost.submits, cost.compute_invocations, cost.vertices, cost.covered_pixels, cost.bytes, cost.elapsed_us);
        if cost.descriptor_batches != 0 {
            let _ = writeln!(text, "descriptor_snapshot_cost dispatches={} rows={} allocation_bytes={} additional_submits=0",
                cost.descriptor_batches, cost.descriptor_rows, cost.descriptor_allocation);
        }
        totals.frames += 1;
        totals.classified += classified;
        totals.unresolved += unresolved;
        totals.open += open;
        totals.snapshot_bytes += transfer_bytes;
        totals.snapshot_recordings += transfer_batches;
        totals.scratch_dispatches += cost.jobs;
        if let Some(spill) = spill {
            spill.drain(text);
        }
    }
}

impl Check {
    fn decisive_branch(&self) -> Option<(&'static str, &'static str, bool)> {
        match self.translation_native? {
            TranslationPredicate::Reader(visit) => visit.decisive_branch(),
            TranslationPredicate::Stage(visit) => visit.decisive_branch(),
        }
    }

    fn has_native_predicate(&self) -> bool {
        let Rule::WifTrans(rule) = self.rule else { return false };
        match self.translation_native {
            Some(TranslationPredicate::Reader(visit)) => {
                let (check, outcome, operand, _) = visit.evidence();
                check == rule && outcome == self.outcome && Some(operand) == self.value
            }
            Some(TranslationPredicate::Stage(visit)) => visit.certifies(rule, self.outcome),
            None => false,
        }
    }
}

fn indirect_group_outcome(
    value: Option<u32>, partial: (u32, u32), threads: bool, local: Option<u32>, limit: u32,
) -> Outcome {
    // VUID-VkDispatchIndirectCommand-x-00417 (Y/Z 00418/00419): "must be less
    // than or equal to" maxComputeWorkGroupCount for the corresponding axis.
    // JOB_ARGS uses ceil(threads / max(1, local)) with a 64-bit numerator.
    // For every u32 word and positive local, ceil(word/local) <= limit iff
    // word <= limit*local. The product fits u64 even at both u32 maxima.
    let scale = if threads {
        let Some(local) = local else {
            let (known_mask, known_value) = value.map_or(partial, |value| (u32::MAX, value));
            return Outcome::WifComp(wifcomp::Domain::IndirectCountAndLocal { known_mask, known_value, limit });
        };
        local.max(1)
    } else {
        1
    };
    let pass_through = (u64::from(limit) * u64::from(scale)).min(u64::from(u32::MAX)) as u32;
    match (value, partial) {
        (Some(word), _) => Outcome::Exact(word <= pass_through),
        (None, (known_mask, known_value)) if known_mask != 0 => Outcome::MaskedInterval { pass_through, known_mask, known_value },
        (None, _) => Outcome::Interval { pass_through },
    }
}

struct Command(At);

impl std::fmt::Display for Command {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "q{}:s{}:#{}", self.0.queue, self.0.submit, self.0.seq)
    }
}

struct DescribeBlocker(Blocker);

impl std::fmt::Display for DescribeBlocker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let b = self.0;
        write!(f, "{}@", b.source)?;
        match b.writer {
            Some(writer) => write!(f, "writer={writer}")?,
            None => f.write_str("writer=?")?,
        }
        write!(f, "/{:#x}+{}/epoch={}", b.base, b.len, b.epoch)
    }
}

fn template_for(result: Outcome, reason: &str) -> String {
    let label = |pass| if pass { "PASS" } else { "FAIL" };
    match result {
        Outcome::WifComp(domain) => domain.template(reason),
        Outcome::Exact(pass) => format!("mode=EXACT outcome={} reason={reason}", label(pass)),
        Outcome::Selector { taken, route } => format!("mode=EXACT selector={route} taken={taken}"),
        Outcome::Policy { pass } => {
            let outcome = if pass { "PASSES-FOR-ALL" } else { "FAILS-FOR-ALL" };
            format!("mode=OVER-VALUES outcome={outcome} domain={reason}")
        }
        Outcome::Disposition { route, encodings: None } =>
            format!("mode=EXACT outcome=DISPOSITION route={route}"),
        Outcome::Disposition { route, encodings: Some(bits) } =>
            format!("mode=OVER-VALUES outcome=DISPOSITION route={route} field_encoding_bits={bits:#x} reason={reason}"),
        Outcome::Assumed { pass, proof } => format!("mode=ASSUMED({proof}) outcome={} reason={reason}", label(pass)),
        Outcome::Tainted { pass, source } => format!("mode=TAINTED source={source} outcome={} sample_only=true coverage=observed_sample reason={reason}", label(pass)),
        Outcome::AssumedSelector { taken, proof, route } => format!("mode=ASSUMED({proof}) selector={route} taken={taken}"),
        Outcome::ImageFenceTainted { pass, specimen } => format!("mode=ASSUMED({specimen}) outcome={} tainted=true sample_only=true reason={reason}", label(pass)),
        Outcome::TaintedPredicate { pass, source } =>
            format!("mode=TAINTED outcome={} sample_only=true source={source} reason={reason}", label(pass)),
        Outcome::TaintedWord(source) => format!("mode=TAINTED outcome=PASS sample_only=true source={source} reason={reason}"),
        Outcome::StageTainted { pass, source } => format!("mode=ASSUMED({source}) outcome={} sample_only=true reason={reason}", label(pass)),
        Outcome::StaticPolicy { taken, proof } => format!("mode=OVER-VALUES outcome={} proof={proof}", if taken { "PASSES-FOR-ALL" } else { "FAILS-FOR-ALL" }),
        Outcome::Interval { pass_through: u32::MAX } =>
            format!("mode=OVER-VALUES outcome=PASSES-FOR-ALL domain=u32 pass=0..=4294967295 coverage=encoded_domain reason={reason}"),
        Outcome::Interval { pass_through } =>
            format!("mode=OVER-VALUES outcome=DEPENDS domain=u32 pass=0..={pass_through} fail={}..=4294967295 coverage=encoded_domain reason={reason}", pass_through + 1),
        Outcome::MaskedInterval { pass_through, known_mask, known_value } => {
            let (min, max) = (known_value, known_value | !known_mask);
            let result = if min > pass_through { "FAILS-FOR-ALL" } else if max <= pass_through { "PASSES-FOR-ALL" } else { "DEPENDS" };
            format!("mode=OVER-VALUES outcome={result} domain=u32&(mask={known_mask:#x},value={known_value:#x}) pass_if=word<={pass_through} min={min} max={max} coverage=encoded_domain reason={reason}")
        }
        Outcome::UnsignedWindow { lo, hi, max } => {
            let hi = hi.min(max);
            let result = if lo > hi { "FAILS-FOR-ALL" } else if lo == 0 && hi == max { "PASSES-FOR-ALL" } else { "DEPENDS" };
            format!("mode=OVER-VALUES outcome={result} domain=0..={max} pass_if={lo}<=value<={hi} fail_if=value<{lo}|value>{hi} coverage=exact_partition reason={reason}")
        }
        Outcome::U32EdgeWindows { low_end, high_start } =>
            format!("mode=OVER-VALUES outcome=DEPENDS domain=u32 pass=0..={low_end}|{high_start}..=4294967295 fail={}..={} coverage=exact_partition reason={reason}", low_end + 1, high_start - 1),
        Outcome::PrefixOrMultiple { max, prefix, divisor } => {
            let passed = prefix.min(max) + max / divisor - prefix.min(max) / divisor;
            let result = if passed == max { "PASSES-FOR-ALL" } else if passed == 0 { "FAILS-FOR-ALL" } else { "DEPENDS" };
            format!("mode=OVER-VALUES outcome={result} domain=1..={max} pass_if=value<={prefix}|value%{divisor}=0 fail_if=value>{prefix}&value%{divisor}!=0 coverage=exact_partition reason={reason}")
        }
        Outcome::Relation { domain, passes_if } =>
            format!("mode=OVER-VALUES outcome=DEPENDS domain={domain:?} pass_if={passes_if:?} fail_if=NOT({passes_if:?}) coverage=exact_partition reason={reason}"),
        Outcome::DescriptorDomain(domain) =>
            format!("mode=OVER-VALUES outcome={} {domain} coverage=exact_partition reason={reason}", domain.label()),
        Outcome::Finite { encodings, pass_bits } => {
            let all = bit_set(encodings);
            let result = if pass_bits == 0 { "FAILS-FOR-ALL" } else if pass_bits == all { "PASSES-FOR-ALL" } else { "DEPENDS" };
            format!("mode=OVER-VALUES outcome={result} domain=0..{} pass_bits={pass_bits:#x} fail_bits={:#x} coverage=exhaustive reason={reason}", encodings - 1, all & !pass_bits)
        }
        Outcome::SampleModes { feasible, pass_bits } => {
            let result = if pass_bits == 0 { "FAILS-FOR-ALL" } else if pass_bits == feasible { "PASSES-FOR-ALL" } else { "DEPENDS" };
            format!("mode=OVER-VALUES outcome={result} domain=aa_log2:0..7,ps_iter_samples:0..7 bit=aa_log2*8+ps_iter_samples feasible_bits={feasible:#x} pass_bits={pass_bits:#x} fail_bits={:#x} coverage=exhaustive reason={reason}", feasible & !pass_bits)
        }
        Outcome::UserSgprCounts { feasible, pass_bits } => {
            let result = if pass_bits == 0 { "FAILS-FOR-ALL" } else if pass_bits == feasible { "PASSES-FOR-ALL" } else { "DEPENDS" };
            format!("mode=OVER-VALUES outcome={result} domain=USER_SGPR:0..63 effective=min(field,32) feasible_bits={feasible:#x} pass_bits={pass_bits:#x} fail_bits={:#x} coverage=exhaustive reason={reason}", feasible & !pass_bits)
        }
        Outcome::ProgramEnable { known_mask, known_bits } => {
            let result = if known_bits != 0 { "PASSES-FOR-ALL" } else { "DEPENDS" };
            let fail = if known_bits == 0 { "MEM_BASE==0" } else { "empty" };
            format!("mode=OVER-VALUES outcome={result} domain=MEM_BASE:u40 known_mask={known_mask:#x} known_bits={known_bits:#x} pass=MEM_BASE!=0 fail={fail} coverage=exact_partition reason={reason}")
        }
        Outcome::InterfaceDomain { success_possible, failure_possible } => {
            let result = match (success_possible, failure_possible) {
                (true, true) => "DEPENDS", (true, false) => "PASSES-FOR-ALL", _ => "FAILS-FOR-ALL",
            };
            let pass = if success_possible { "all_pin_and_choice_rows_pass" } else { "empty" };
            let fail = if failure_possible { "any_pin_or_choice_row_fails" } else { "empty" };
            format!("mode=OVER-VALUES outcome={result} domain=stage_interface_fields pass={pass} fail={fail} coverage=exact_partition reason={reason}")
        }
        Outcome::StageSpecDomain { passes, fails } => {
            let result = match (passes, fails) {
                (true, true) => "DEPENDS",
                (true, false) => "PASSES-FOR-ALL",
                _ => "FAILS-FOR-ALL",
            };
            format!("mode=OVER-VALUES outcome={result} domain=graphics_stage_register_fields pass_possible={passes} fail_possible={fails} reason={reason}")
        }
        Outcome::PacketExtentDomain { counted_passes, single_fits } => {
            let result = if single_fits || counted_passes != 0 { "DEPENDS" } else { "FAILS-FOR-ALL" };
            format!("mode=OVER-VALUES outcome={result} domain=pm4_type:u2,count:u14 type0_pass_count_below={counted_passes} type1=undefined type2_fits={single_fits} type3_pass_count_below={} type3_count_0x3fff_fits={single_fits} coverage=exact_partition reason={reason}", counted_passes.min(0x3fff))
        }
        Outcome::VertexOutputDomain { reads_layout } => {
            if reads_layout {
                format!("mode=OVER-VALUES outcome=DEPENDS domain=PA_CL_VS_OUT_CNTL:u32 mask=0xefffff pass=layout_constraints_met fail=any_layout_constraint_violated pass_example=0x0 fail_example=0x1 coverage=exact_partition reason={reason}")
            } else {
                format!("mode=OVER-VALUES outcome=PASSES-FOR-ALL domain=PA_CL_VS_OUT_CNTL:u32 pass=all fail=empty selector=no_extra_position_export coverage=exact_partition reason={reason}")
            }
        }
        Outcome::RdnaProjection(domain) => wiftrans_rdna::describe_projection(domain, reason),
        Outcome::RdnaMasked(domain) => wiftrans_rdna::describe_masked(domain, reason),
        Outcome::RdnaBounded(domain) => wiftrans_rdna::describe_bounded(domain, reason),
        Outcome::RdnaEmission(proof) => wiftrans_rdna::describe_emission(proof, reason),
        Outcome::DescriptorClasses { passed, failed } => {
            let label = if failed == 0 { "PASSES-FOR-ALL" } else if passed == 0 { "FAILS-FOR-ALL" } else { "DEPENDS" };
            format!("mode=OVER-VALUES outcome={label} domain=compute_descriptor_specializations pass={passed} fail={failed} coverage=covering_partition proof={reason}")
        }
        Outcome::RdnaNative(check) => wiftrans_rdna::describe_native(check, reason),
        Outcome::RdnaOpcodes(domain) => wiftrans_rdna::describe_opcodes(domain, reason),
        Outcome::RdnaWaveProof(check) => wiftrans_rdna::describe_native(check, reason) + " selector=wave_or_proof",
        Outcome::RdnaWaveProjection(domain) => wiftrans_rdna::describe_projection(domain, reason) + " selector=wave_or_proof",
        Outcome::RdnaWaveMasked(domain) => wiftrans_rdna::describe_masked(domain, reason) + " selector=wave_or_proof",
        Outcome::MaskEqual { mask, expected } =>
            format!("mode=OVER-VALUES outcome=DEPENDS domain=u32 pass=(word&{mask:#x})=={expected:#x} fail=(word&{mask:#x})!={expected:#x} coverage=exact_partition reason={reason}"),
        Outcome::DrawDomain(domain) => domain.report(reason),
        Outcome::DrawTainted { pass, evidence } => format!("mode=ASSUMED({evidence}) outcome={} sample_only=true reason={reason}", label(pass)),
        Outcome::WordEquality =>
            format!("mode=OVER-VALUES outcome=DEPENDS domain=u32xu32 pass=left==right fail=left!=right coverage=exact_partition reason={reason}"),
        Outcome::PairOffsets { pairs, last_register } =>
            format!("mode=OVER-VALUES outcome=DEPENDS domain={pairs}xu16 pass=all_offsets<={last_register} fail=any_offset>{last_register} coverage=exact_partition reason={reason}"),
        Outcome::MaskedBranch { func, mask, reference, can_take, can_skip } => {
            let result = match (can_take, can_skip) {
                (true, true) => "DEPENDS",
                (true, false) => "PASSES-FOR-ALL",
                _ => "FAILS-FOR-ALL",
            };
            format!("mode=OVER-VALUES outcome={result} domain=u64 guard=agc_compare_{func}(word&{mask:#x},{reference:#x}) coverage=exact_partition reason={reason}")
        }
        Outcome::BranchTargets { func, mask, reference, feasible, pass } => {
            let result = if pass == 0 { "FAILS-FOR-ALL" } else if pass == feasible { "PASSES-FOR-ALL" } else { "DEPENDS" };
            format!("mode=OVER-VALUES outcome={result} domain=u64 select=agc_compare_{func}(word&{mask:#x},{reference:#x}) pass_routes={pass:#x} fail_routes={:#x} false_bit=0 true_bit=1 coverage=exact_partition reason={reason}", feasible & !pass)
        }
        Outcome::ProbeObserved { groups, pc, register, missing_users, slot, hits, identity } =>
            format!("mode=PROBE outcome={} groups={groups:?} pc={pc:#x} register_word={register} slot={slot} invocation={identity:?} hits={hits} zero_filled_user_mask={missing_users:#x} coverage=sampled", if hits == 1 { "PASS" } else { "FAIL" }),
        Outcome::ProbeOverflow { reserved, slots } =>
            format!("mode=PROBE outcome=UNRESOLVED coverage={reason} reserved={reserved} slots={slots}"),
        Outcome::ZeroDepends =>
            "mode=OVER-VALUES outcome=DEPENDS guard=any_count_zero pass=any_missing_word_zero fail=all_missing_words_nonzero coverage=encoded_domain".to_owned(),
        Outcome::ImageDomain(domain) => domain.template(reason),
        Outcome::ImageValues { set, actual } => set.template(actual, reason),
        Outcome::ImageTainted { source, pass } => format!(
            "mode=ASSUMED(tainted:{source}) outcome={} sample_only=true repair_domain=unresolved reason={reason}", label(pass)),

        Outcome::ImageFenceDomain(domain) => domain.template(reason),
        Outcome::NotApplicable(selector) => format!("mode=EXACT outcome=N/A selector={selector}"),
        Outcome::RuntimeCall(call) => format!("mode=RUNTIME outcome=AWAITING-CALL call={call} reason={reason}"),
        Outcome::Residual(cause) => format!("mode=RESIDUAL outcome=UNOBSERVED coverage={cause} reason={reason}"),
        Outcome::Unresolved(cause) => format!("mode=OVER-VALUES outcome=UNRESOLVED coverage={cause} reason={reason}"),
    }
}

fn bit_set(encodings: u8) -> u64 {
    u64::MAX >> (64 - encodings)
}

fn category(outcome: Outcome, conditional: bool) -> Option<u8> {
    match outcome {
        Outcome::WifComp(domain) => domain.category(conditional),
        Outcome::Exact(false) if conditional => Some(2),
        Outcome::Exact(false) => Some(1),
        Outcome::Assumed { pass: false, .. } => Some(2),
        Outcome::Interval { pass_through } if pass_through != u32::MAX => Some(4),
        Outcome::MaskedInterval { pass_through, known_mask, known_value } if known_value | !known_mask > pass_through =>
            Some(if known_value > pass_through && conditional { 2 } else if known_value > pass_through { 1 } else { 4 }),
        Outcome::UnsignedWindow { lo, hi, max } if lo > hi.min(max) => Some(if conditional { 2 } else { 1 }),
        Outcome::UnsignedWindow { lo, hi, max } if lo != 0 || hi < max => Some(4),
        Outcome::U32EdgeWindows { .. } | Outcome::Relation { .. } => Some(4),
        Outcome::DescriptorDomain(domain) => match domain.label() {
            "FAILS-FOR-ALL" => Some(if conditional { 2 } else { 1 }),
            "DEPENDS" => Some(4),
            _ => None,
        },
        Outcome::PrefixOrMultiple { max, prefix, divisor }
            if max - prefix.min(max) != max / divisor - prefix.min(max) / divisor => Some(4),
        Outcome::Finite { encodings, pass_bits } if pass_bits == 0 || pass_bits != bit_set(encodings) =>
            Some(if pass_bits == 0 { if conditional { 2 } else { 1 } } else { 4 }),
        Outcome::MaskEqual { .. } => Some(4),
        Outcome::DrawDomain(domain) => domain.category(conditional),
        Outcome::DrawTainted { .. } => Some(8),
        Outcome::Tainted { pass: false, .. } => Some(8),
        Outcome::ImageDomain(domain) if domain.depends() => Some(4),
        Outcome::ImageValues { set, .. } if set.has_failures() => Some(4),
        Outcome::ImageTainted { .. } => Some(8),
        Outcome::ImageFenceDomain(domain) if domain.depends() => Some(4),
        Outcome::ImageFenceDomain(domain) if domain.fails_for_all() => Some(2),
        Outcome::ImageFenceTainted { pass: false, .. } => Some(8),
        Outcome::TaintedPredicate { pass: false, .. } | Outcome::RuntimeCall(_) | Outcome::Residual(_) | Outcome::Unresolved(_) => Some(8),
        Outcome::SampleModes { feasible, pass_bits } if pass_bits != feasible => Some(if pass_bits == 0 { 2 } else { 4 }),
        Outcome::UserSgprCounts { feasible, pass_bits } if pass_bits != feasible => Some(if pass_bits == 0 { 2 } else { 4 }),
        Outcome::ProgramEnable { known_bits: 0, .. } => Some(4),
        Outcome::InterfaceDomain { success_possible, failure_possible: true } => Some(if success_possible { 4 } else { 2 }),
        Outcome::StageSpecDomain { passes, fails: true } => Some(if passes { 4 } else { 2 }),
        Outcome::PacketExtentDomain { counted_passes, single_fits } =>
            Some(if single_fits || counted_passes != 0 { 4 } else { 2 }),
        Outcome::MaskEqual { .. } | Outcome::WordEquality | Outcome::PairOffsets { .. } => Some(4),
        Outcome::MaskedBranch { can_take: true, can_skip: true, .. } => Some(4),
        Outcome::BranchTargets { feasible, pass, .. } if pass != feasible => Some(if pass == 0 { 2 } else { 4 }),
        Outcome::StageTainted { pass: false, .. } => Some(8),
        Outcome::ProbeObserved { .. } | Outcome::ProbeOverflow { .. } => Some(8),
        Outcome::RdnaProjection(domain) => wiftrans_rdna::category(domain, conditional),
        Outcome::RdnaMasked(domain) => wiftrans_rdna::masked_category(domain, conditional),
        Outcome::RdnaBounded(domain) if domain.pass_through < domain.max => Some(4),
        Outcome::RdnaEmission(proof) => wiftrans_rdna::emission_category(proof, conditional),
        Outcome::DescriptorClasses { passed: 0, .. } => Some(if conditional { 2 } else { 1 }),
        Outcome::DescriptorClasses { failed, .. } if failed != 0 => Some(4),
        Outcome::RdnaNative(check) if !check.passed() => Some(if conditional || check.assumption().is_some() { 2 } else { 1 }),
        Outcome::RdnaOpcodes(domain) if domain.fail.iter().any(|&word| word != 0) => Some(4),
        _ => None,
    }
}

#[derive(Default)]
struct CategoryCounts {
    now: usize,
    assumed: usize,
    dependent: usize,
    unresolved: usize,
    overlap: usize,
    union: usize,
}

impl CategoryCounts {
    fn of(masks: impl Iterator<Item = u8>) -> Self {
        let mut result = Self::default();
        for mask in masks {
            result.now += usize::from(mask & 1 != 0);
            result.assumed += usize::from(mask & 2 != 0);
            result.dependent += usize::from(mask & 4 != 0);
            result.unresolved += usize::from(mask & 8 != 0);
            result.overlap += usize::from(mask.count_ones() > 1);
            result.union += 1;
        }
        result
    }

    fn add(&mut self, other: Self) {
        self.now += other.now;
        self.assumed += other.assumed;
        self.dependent += other.dependent;
        self.unresolved += other.unresolved;
        self.overlap += other.overlap;
        self.union += other.union;
    }

    fn text(&self, text: &mut String, reason: &str) {
        let _ = writeln!(text, "whatif_reason={reason:?} failing_now={} failing_after_assumptions={} value_dependent={} unresolved={} overlap={} union={}",
            self.now, self.assumed, self.dependent, self.unresolved, self.overlap, self.union);
    }
}

#[derive(Default)]
pub(crate) struct Summary {
    frames: usize,
    classified: usize,
    unresolved: usize,
    open: usize,
    snapshot_bytes: usize,
    snapshot_recordings: usize,
    scratch_dispatches: usize,
    reasons: BTreeMap<String, CategoryCounts>,
}

impl Summary {
    fn text(&self, text: &mut String) {
        let _ = writeln!(text, "# WHATIF v1 scope={} frames={} classified={} unresolved={} open_subtrees={} scratch_dispatches={} snapshot_bytes={} snapshot_recordings={}",
            if self.frames == 0 { "empty" } else { "frames_visited" }, self.frames, self.classified, self.unresolved, self.open, self.scratch_dispatches, self.snapshot_bytes, self.snapshot_recordings);
        for (reason, counts) in &self.reasons {
            counts.text(text, reason);
        }
    }
}
