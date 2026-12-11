//! Sealed outcomes of the packet reader's native guards.

use super::{At, Flow, Reader, ReplayDiagnostics, WhatIfOutcome, WhatIfPolicy, sites};
use rdna::seal::{Evaluation, EvaluationPolicy, Input, Occurrence, Off, On, Provenance, RowKey};

const NESTED: &str = "crates/runtime/src/gpu/native_frame/reader.rs::nested";
const PACKET: &str = "crates/runtime/src/gpu/native_frame/reader.rs::packet";
const PACKET_BODY: &str = "crates/runtime/src/gpu/native_frame/reader.rs::packet_body";
const REACHED: &str = "reached reader or stage decision under the named prerequisites";
const OPERANDS: &str = "reader or stage operands available, or the named proof/value domain";

const fn row(
    owner: &'static str,
    check: &'static str,
    prerequisite: &'static str,
) -> RowKey<'static> {
    RowKey {
        family: "wiftrans",
        owner,
        check,
        part: "0",
        prerequisite,
    }
}

pub(super) trait Decision {
    type Operand;
    type Output;
    const ROW: RowKey<'static>;
    const FACTS: &'static str;
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        operand: Self::Operand,
    ) -> Self::Output;

    fn input_shape(_: &Self::Operand) -> (&'static str, &'static str, Provenance) {
        (
            "recorded_packet",
            "command_inputs",
            Provenance::Exact { facts: Self::FACTS },
        )
    }
}

#[inline(always)]
fn adopt_packet_decision<P: EvaluationPolicy, G: Decision>(
    evaluation: &mut Evaluation<'_, P>,
    operand: G::Operand,
) -> G::Output {
    let result = G::decide(evaluation, operand);
    rdna::consume_decision!(
        P,
        evaluation,
        "translation.reader.packet.guard.consume",
        result
    )
}

impl<D: ReplayDiagnostics> Reader<D> {
    #[inline(always)]
    pub(super) fn packet_decision<G: Decision>(
        &mut self,
        at: u64,
        operand: G::Operand,
    ) -> G::Output {
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            return self.observe_packet_decision::<G>(self.reader_at(at), operand);
        }
        adopt_packet_decision::<Off, G>(&mut Evaluation::off(), operand)
    }

    #[inline(always)]
    pub(super) fn packet_decision_at<G: Decision>(
        &mut self,
        at: At,
        operand: G::Operand,
    ) -> G::Output {
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            return self.observe_packet_decision::<G>(at, operand);
        }
        adopt_packet_decision::<Off, G>(&mut Evaluation::off(), operand)
    }

    #[inline(never)]
    fn observe_packet_decision<G: Decision>(&mut self, at: At, operand: G::Operand) -> G::Output {
        let mut pending = Some(operand);
        let mut result = None;
        if let Some(hook) = &mut self.hook {
            hook.with_what_if_packet_decisions(&mut |batch, run| {
                let operand = pending.take().expect("one packet decision");
                let mut evaluation = Evaluation::<On>::begin(batch, || {
                    let (scenario, class, provenance) = G::input_shape(&operand);
                    Input {
                        row: G::ROW,
                        scenario,
                        class,
                        occurrence: Occurrence {
                            command: at.cmd(),
                            version: at.submit,
                            generation: at.packet,
                        },
                        run,
                        provenance,
                        device_offer: 0,
                        specialization: "native PM4 packet reader",
                    }
                });
                result = Some(adopt_packet_decision::<On, G>(&mut evaluation, operand));
            });
        }
        if let Some(operand) = pending {
            return adopt_packet_decision::<Off, G>(&mut Evaluation::off(), operand);
        }
        result.expect("packet decision consumed")
    }

    #[inline(always)]
    pub(super) fn packet_check<G: Decision<Output = bool>>(
        &mut self,
        at: u64,
        site: sites::Site,
        operand: G::Operand,
        value: u64,
        reason: &'static str,
    ) -> bool {
        let pass = self.packet_decision::<G>(at, operand);
        self.reader_source(
            self.reader_at(at),
            site,
            WhatIfOutcome::Exact(pass),
            Some(value),
            reason,
        );
        pass
    }

    #[inline(always)]
    pub(super) fn packet_assume_cond_read_proof(&mut self, at: u64, address: u64) {
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            self.report_cond_read_premise(at, address);
        }
    }

    #[inline(never)]
    fn report_cond_read_premise(&mut self, at: u64, address: u64) {
        let allowed = self.packet_decision::<CondVisible>(at, CondProof::Supplied);
        self.what_if_reader(
            at,
            super::TranslationCheck::Site(sites::COND_VISIBLE),
            WhatIfOutcome::Assumed {
                pass: allowed,
                proof: COND_READ_PROOF,
            },
            Some(address),
            "-",
        );
        if allowed {
            let stop = self.packet_decision::<CondProofStop>(at, CondProof::Supplied);
            self.what_if_reader(
                at,
                super::TranslationCheck::Site(sites::COND_PROOF_STOP),
                WhatIfOutcome::Assumed {
                    pass: stop.is_some(),
                    proof: COND_READ_PROOF,
                },
                Some(address),
                "-",
            );
            if stop.is_none() {
                self.report_cond_word_domain(at);
            }
        }
    }

    #[inline(never)]
    fn report_cond_word_domain(&mut self, at: u64) {
        let zero = self.packet_decision::<CondWord>(at, CondWordInput::Representative(0));
        let nonzero = self.packet_decision::<CondWord>(at, CondWordInput::Representative(1));
        let outcome = match (zero, nonzero) {
            (true, false) => WhatIfOutcome::MaskEqual {
                mask: u32::MAX,
                expected: 0,
            },
            (false, true) => WhatIfOutcome::Unresolved("cond_exec_nonzero_selector"),
            _ => WhatIfOutcome::Exact(zero),
        };
        self.what_if_reader(
            at,
            super::TranslationCheck::Site(sites::COND_WORD),
            outcome,
            None,
            "-",
        );
    }

    #[inline(always)]
    pub(super) fn packet_short_draw(&mut self, at: u64, opcode: u32) -> bool {
        let pass = self.packet_decision::<ShortDraw>(at, opcode);
        self.reader_source(
            self.reader_at(at),
            sites::PACKET_SHORT_DRAW,
            WhatIfOutcome::Policy { pass },
            Some(u64::from(opcode)),
            "shared_minimum_never_excludes_draw_or_dispatch",
        );
        pass
    }

    #[inline(always)]
    pub(super) fn packet_policy<G: Decision<Operand = bool, Output = bool>>(
        &mut self,
        at: u64,
        site: sites::Site,
        enabled: bool,
        value: u64,
        domain: &'static str,
    ) -> bool {
        let pass = self.packet_decision::<G>(at, enabled);
        self.reader_source(
            self.reader_at(at),
            site,
            WhatIfOutcome::Policy { pass },
            Some(value),
            domain,
        );
        pass
    }

    #[inline(always)]
    pub(super) fn packet_selector<G: Decision<Output = bool>>(
        &mut self,
        at: u64,
        site: sites::Site,
        operand: G::Operand,
        value: u64,
        route: &'static str,
    ) -> bool {
        let taken = self.packet_decision::<G>(at, operand);
        self.reader_source(
            self.reader_at(at),
            site,
            WhatIfOutcome::Selector { taken, route },
            Some(value),
            "-",
        );
        taken
    }
}

pub(super) struct NestedSize;
impl Decision for NestedSize {
    type Operand = u32;
    type Output = bool;
    const ROW: RowKey<'static> = row(NESTED, "site.770c64b79703.1", OPERANDS);
    const FACTS: &'static str = "INDIRECT_BUFFER or AGC BRANCH decoded size";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        size: Self::Operand,
    ) -> bool {
        if size == 0 {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.nested_size.yes",
                true
            )
        } else {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.nested_size.no",
                false
            )
        }
    }
}

pub(super) struct NestedDepth;
impl Decision for NestedDepth {
    type Operand = u32;
    type Output = bool;
    const ROW: RowKey<'static> = row(NESTED, "site.00287ba29ae7.1", OPERANDS);
    const FACTS: &'static str = "current reader depth and fixed walk limit";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        depth: Self::Operand,
    ) -> bool {
        if depth <= super::MAX_DEPTH {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.nested_depth.yes",
                true
            )
        } else {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.nested_depth.no",
                false
            )
        }
    }
}

pub(super) struct UnprovedWrites;
impl Decision for UnprovedWrites {
    type Operand = (u32, bool, u32);
    type Output = bool;
    const ROW: RowKey<'static> = row(PACKET, "site.e822df87fad8.1", REACHED);
    const FACTS: &'static str = "type-3 header, active SET_PREDICATION, and decoded opcode";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        (header, has_predicate, opcode): Self::Operand,
    ) -> bool {
        if header & 1 != 0 && has_predicate && !super::draw_or_dispatch(opcode) {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.packet_unprove.yes",
                true
            )
        } else {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.packet_unprove.no",
                false
            )
        }
    }
}

pub(super) struct PayloadFits;
impl Decision for PayloadFits {
    type Operand = (u32, u64);
    type Output = bool;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.37f2980403e5.1", OPERANDS);
    const FACTS: &'static str = "type-3 opcode and exact payload length";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        (opcode, words): Self::Operand,
    ) -> bool {
        if super::pm4_min::payload_fits(opcode, words) {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.packet_size.yes",
                true
            )
        } else {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.packet_size.no",
                false
            )
        }
    }
}

pub(super) struct PacketPredicate;
impl Decision for PacketPredicate {
    type Operand = bool;
    type Output = bool;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.cdab0e8e5b9b.1", REACHED);
    const FACTS: &'static str =
        "type-3 predicate bit, active SET_PREDICATION, and native draw admission";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        unmodelled: Self::Operand,
    ) -> bool {
        if !unmodelled {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.packet_pred_unmodelled.yes",
                true
            )
        } else {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.packet_pred_unmodelled.no",
                false
            )
        }
    }
}

pub(super) struct PrivateMarker;
impl Decision for PrivateMarker {
    type Operand = bool;
    type Output = bool;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.61be1094fbdf.1", OPERANDS);
    const FACTS: &'static str = "readable AGC NOP wrapper length and DS_MAGIC";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        magic: Self::Operand,
    ) -> bool {
        if magic {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.private_marker.yes",
                true
            )
        } else {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.private_marker.no",
                false
            )
        }
    }
}

pub(super) struct PrivateContext;
impl Decision for PrivateContext {
    type Operand = bool;
    type Output = bool;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.f56876dd0d6d.1", REACHED);
    const FACTS: &'static str = "enabled recorded packet context and decoded AGC private operation";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        private_draw: Self::Operand,
    ) -> bool {
        if private_draw {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.packet_private_context.yes",
                true
            )
        } else {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.packet_private_context.no",
                false
            )
        }
    }
}

pub(super) struct ContextReserved;
impl Decision for ContextReserved {
    type Operand = u32;
    type Output = bool;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.768d8244708f.1", OPERANDS);
    const FACTS: &'static str = "SET_CONTEXT_REG ordinal 2";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        offset: Self::Operand,
    ) -> bool {
        if offset >> 16 == 0 {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.context_reserved.yes",
                true
            )
        } else {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.context_reserved.no",
                false
            )
        }
    }
}

pub(super) struct ShaderReserved;
impl Decision for ShaderReserved {
    type Operand = u32;
    type Output = bool;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.5aea2a55dc1b.1", OPERANDS);
    const FACTS: &'static str = "SET_SH_REG ordinal 2";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        offset: Self::Operand,
    ) -> bool {
        if offset >> 23 == 0 {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.sh_reserved.yes",
                true
            )
        } else {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.sh_reserved.no",
                false
            )
        }
    }
}

pub(super) struct ShaderRun;
impl Decision for ShaderRun {
    type Operand = bool;
    type Output = bool;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.a52e9cd4fe94.1", OPERANDS);
    const FACTS: &'static str =
        "SH register range result, from Regs::run_fits over decoded first and count";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        fits: Self::Operand,
    ) -> bool {
        if fits {
            rdna::decide!(P, evaluation, "translation.reader.packet.sh_run.yes", true)
        } else {
            rdna::decide!(P, evaluation, "translation.reader.packet.sh_run.no", false)
        }
    }
}

pub(super) struct UconfigReserved;
impl Decision for UconfigReserved {
    type Operand = u32;
    type Output = bool;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.768d8244708f.2", OPERANDS);
    const FACTS: &'static str = "SET_UCONFIG_REG ordinal 2";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        offset: Self::Operand,
    ) -> bool {
        if offset >> 16 == 0 {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.uconfig_reserved.yes",
                true
            )
        } else {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.uconfig_reserved.no",
                false
            )
        }
    }
}

pub(super) struct UconfigIndexReserved;
impl Decision for UconfigIndexReserved {
    type Operand = u32;
    type Output = bool;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.2e970eb4f922.1", OPERANDS);
    const FACTS: &'static str = "SET_UCONFIG_REG_INDEX ordinal 2";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        offset: Self::Operand,
    ) -> bool {
        if (offset >> 16) & 0xFFF == 0 {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.uconfig_index_reserved.yes",
                true
            )
        } else {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.uconfig_index_reserved.no",
                false
            )
        }
    }
}

pub(super) struct WriteInstances;
impl Decision for WriteInstances {
    type Operand = bool;
    type Output = bool;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.aeaa07d80e73.1", REACHED);
    const FACTS: &'static str = "UCONFIG register-write result and decoded packet extent";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        written: Self::Operand,
    ) -> bool {
        if written {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.packet_uc_instances.yes",
                true
            )
        } else {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.packet_uc_instances.no",
                false
            )
        }
    }
}

pub(super) struct UconfigIndexRun;
impl Decision for UconfigIndexRun {
    type Operand = bool;
    type Output = bool;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.25d3ef227cc7.1", OPERANDS);
    const FACTS: &'static str = "UCONFIG register range result from Regs::run_fits";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        fits: Self::Operand,
    ) -> bool {
        if fits {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.uconfig_index_run.yes",
                true
            )
        } else {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.uconfig_index_run.no",
                false
            )
        }
    }
}

pub(super) struct ContextShadow;
impl Decision for ContextShadow {
    type Operand = bool;
    type Output = bool;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.9abc4e081579.1", OPERANDS);
    const FACTS: &'static str = "CONTEXT_CONTROL load and shadow enable words";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        uses_shadow: Self::Operand,
    ) -> bool {
        if !uses_shadow {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.context_shadow.yes",
                true
            )
        } else {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.context_shadow.no",
                false
            )
        }
    }
}

pub(super) struct LoadContext;
impl Decision for LoadContext {
    type Operand = u32;
    type Output = bool;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.716dc03221aa.1", OPERANDS);
    const FACTS: &'static str = "CONTEXT_CONTROL ordinal 2";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        load: Self::Operand,
    ) -> bool {
        if load & (1 << 1) != 0 {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.context_load_ctx.yes",
                true
            )
        } else {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.context_load_ctx.no",
                false
            )
        }
    }
}

pub(super) struct LoadShader;
impl Decision for LoadShader {
    type Operand = u32;
    type Output = bool;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.79c84746d138.1", OPERANDS);
    const FACTS: &'static str = "CONTEXT_CONTROL ordinal 2";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        load: Self::Operand,
    ) -> bool {
        if load & (1 << 16 | 1 << 24) != 0 {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.context_load_sh.yes",
                true
            )
        } else {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.context_load_sh.no",
                false
            )
        }
    }
}

pub(super) struct LoadUconfig;
impl Decision for LoadUconfig {
    type Operand = u32;
    type Output = bool;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.069ea42d91b4.1", OPERANDS);
    const FACTS: &'static str = "CONTEXT_CONTROL ordinal 2";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        load: Self::Operand,
    ) -> bool {
        if load & (1 << 15) != 0 {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.context_load_uc.yes",
                true
            )
        } else {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.context_load_uc.no",
                false
            )
        }
    }
}

pub(super) struct OcclusionEvent;
impl Decision for OcclusionEvent {
    type Operand = u32;
    type Output = bool;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.acbd118cb736.1", OPERANDS);
    const FACTS: &'static str = "EVENT_WRITE event type";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        event: Self::Operand,
    ) -> bool {
        if super::occlusion_event(event) {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.event_occlusion.yes",
                true
            )
        } else {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.event_occlusion.no",
                false
            )
        }
    }
}

pub(super) struct PipelineEvent;
impl Decision for PipelineEvent {
    type Operand = u32;
    type Output = bool;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.ecd0294337d6.1", OPERANDS);
    const FACTS: &'static str = "EVENT_WRITE event type after the occlusion check";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        event: Self::Operand,
    ) -> bool {
        if event == super::EVENT_SAMPLE_PIPELINESTAT {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.event_pipeline.yes",
                true
            )
        } else {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.event_pipeline.no",
                false
            )
        }
    }
}

pub(super) struct StreamoutEvent;
impl Decision for StreamoutEvent {
    type Operand = u32;
    type Output = bool;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.ef7dcf8b67dc.1", OPERANDS);
    const FACTS: &'static str = "EVENT_WRITE event type after the occlusion and pipeline checks";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        event: Self::Operand,
    ) -> bool {
        if super::streamout_stat_event(event) {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.event_streamout.yes",
                true
            )
        } else {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.event_streamout.no",
                false
            )
        }
    }
}

pub(super) struct EventIndex;
impl Decision for EventIndex {
    type Operand = bool;
    type Output = bool;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.6612a5252324.1", OPERANDS);
    const FACTS: &'static str = "unnamed EVENT_WRITE type and its event index";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        valid: Self::Operand,
    ) -> bool {
        if valid {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.event_index.yes",
                true
            )
        } else {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.event_index.no",
                false
            )
        }
    }
}

pub(super) struct EventAddress;
impl Decision for EventAddress {
    type Operand = (u32, u32);
    type Output = bool;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.ba5090a6c0d5.1", OPERANDS);
    const FACTS: &'static str = "EVENT_WRITE event type and index";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        (event, index): Self::Operand,
    ) -> bool {
        if super::event_address_index(event) == Some(index) {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.event_address_form.yes",
                true
            )
        } else {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.event_address_form.no",
                false
            )
        }
    }
}

pub(super) struct EventAddressSize;
impl Decision for EventAddressSize {
    type Operand = u64;
    type Output = bool;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.03713a4b7086.1", OPERANDS);
    const FACTS: &'static str = "address-bearing EVENT_WRITE payload length";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        words: Self::Operand,
    ) -> bool {
        if words >= 3 {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.event_address_size.yes",
                true
            )
        } else {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.event_address_size.no",
                false
            )
        }
    }
}

pub(super) struct EventAddressHigh;
impl Decision for EventAddressHigh {
    type Operand = u32;
    type Output = bool;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.1dc4e0756ec2.1", OPERANDS);
    const FACTS: &'static str = "address-bearing EVENT_WRITE high address word";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        high: Self::Operand,
    ) -> bool {
        if !super::address_beyond_48_bits(high) {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.event_address_high.yes",
                true
            )
        } else {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.event_address_high.no",
                false
            )
        }
    }
}

pub(super) struct EventAddressLow;
impl Decision for EventAddressLow {
    type Operand = u32;
    type Output = bool;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.49311fa38c24.1", OPERANDS);
    const FACTS: &'static str = "address-bearing EVENT_WRITE low address word";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, low: Self::Operand) -> bool {
        if low & 7 == 0 {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.event_address_low.yes",
                true
            )
        } else {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.event_address_low.no",
                false
            )
        }
    }
}

pub(super) struct DataBase;
impl Decision for DataBase {
    type Operand = bool;
    type Output = bool;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.26bd4dc21842.1", OPERANDS);
    const FACTS: &'static str = "SET_BASE index and address low word";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        data: Self::Operand,
    ) -> bool {
        if data {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.base_data.yes",
                true
            )
        } else {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.base_data.no",
                false
            )
        }
    }
}

pub(super) struct ArgumentBase;
impl Decision for ArgumentBase {
    type Operand = bool;
    type Output = bool;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.726abdcce954.1", OPERANDS);
    const FACTS: &'static str = "SET_BASE index, address low word and shader type";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        args: Self::Operand,
    ) -> bool {
        if args {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.base_args.yes",
                true
            )
        } else {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.base_args.no",
                false
            )
        }
    }
}

pub(super) struct ComputeBase;
impl Decision for ComputeBase {
    type Operand = bool;
    type Output = bool;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.185bf001d06a.1", OPERANDS);
    const FACTS: &'static str = "accepted SET_BASE argument base and header shader type";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        compute: Self::Operand,
    ) -> bool {
        if compute {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.base_compute.yes",
                true
            )
        } else {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.base_compute.no",
                false
            )
        }
    }
}

pub(super) struct DmaSource;
impl Decision for DmaSource {
    type Operand = bool;
    type Output = bool;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.dc39121351cd.1", OPERANDS);
    const FACTS: &'static str = "native DMA_DATA source-field admission from ordinals 2 and 7";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        defined: Self::Operand,
    ) -> bool {
        if defined {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.dma_source.yes",
                true
            )
        } else {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.dma_source.no",
                false
            )
        }
    }
}

pub(super) struct CondMapped;
impl Decision for CondMapped {
    type Operand = bool;
    type Output = bool;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.8b85e8a3176d.1", OPERANDS);
    const FACTS: &'static str = "COND_EXEC predicate-address lookup against the host mapping";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        mapped: Self::Operand,
    ) -> bool {
        if mapped {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.cond_mapped.yes",
                true
            )
        } else {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.cond_mapped.no",
                false
            )
        }
    }
}

pub(super) struct IndirectVmid;
impl Decision for IndirectVmid {
    type Operand = u32;
    type Output = bool;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.5938ad9272bc.1", OPERANDS);
    const FACTS: &'static str = "INDIRECT_BUFFER ordinal 4";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        control: Self::Operand,
    ) -> bool {
        if (control >> 24) & 0xF == 0 {
            rdna::decide!(P, evaluation, "translation.reader.packet.ib_vmid.yes", true)
        } else {
            rdna::decide!(P, evaluation, "translation.reader.packet.ib_vmid.no", false)
        }
    }
}

pub(super) struct IndirectResume;
impl Decision for IndirectResume {
    type Operand = u32;
    type Output = bool;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.1f46b885fa3a.1", OPERANDS);
    const FACTS: &'static str = "INDIRECT_BUFFER ordinal 4 after VMID check";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        control: Self::Operand,
    ) -> bool {
        if control & (1 << 30) == 0 {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.ib_resume.yes",
                true
            )
        } else {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.ib_resume.no",
                false
            )
        }
    }
}

pub(super) struct IndirectChain;
impl Decision for IndirectChain {
    type Operand = u32;
    type Output = bool;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.607e848fd2e0.1", OPERANDS);
    const FACTS: &'static str = "INDIRECT_BUFFER ordinal 4 after VMID and pre_resume checks";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        control: Self::Operand,
    ) -> bool {
        if control & (1 << 20) != 0 {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.ib_chain.yes",
                true
            )
        } else {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.ib_chain.no",
                false
            )
        }
    }
}

pub(super) struct RewindValid;
impl Decision for RewindValid {
    type Operand = bool;
    type Output = bool;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.eddbbd8d50ed.1", OPERANDS);
    const FACTS: &'static str = "REWIND valid bit from the fetched command";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        valid: Self::Operand,
    ) -> bool {
        if valid {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.rewind_valid.yes",
                true
            )
        } else {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.rewind_valid.no",
                false
            )
        }
    }
}

pub(super) struct PacketPredicated;
impl Decision for PacketPredicated {
    type Operand = (u32, bool);
    type Output = bool;
    const ROW: RowKey<'static> = row(PACKET, "site.c4019ad8f857.1", REACHED);
    const FACTS: &'static str =
        "type-3 predicate bit and active SET_PREDICATION in the replay ledger";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        (header, has_predicate): Self::Operand,
    ) -> bool {
        if header & 1 != 0 && has_predicate {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.packet_ledger.yes",
                true
            )
        } else {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.packet_ledger.no",
                false
            )
        }
    }
}

pub(super) struct NoContext;
impl Decision for NoContext {
    type Operand = bool;
    type Output = bool;
    const ROW: RowKey<'static> = row(PACKET, "site.37b5041d72ef.1", REACHED);
    const FACTS: &'static str = "reader replay diagnostics policy";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, enabled: bool) -> bool {
        if enabled {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.no_context.no",
                false
            )
        } else {
            true
        }
    }
}

pub(super) struct SaveContext;
impl Decision for SaveContext {
    type Operand = (At, u32, bool);
    type Output = (At, u32, bool);
    const ROW: RowKey<'static> = row(PACKET, "site.a5c71dd9f9ea.1", REACHED);
    const FACTS: &'static str = "enabled replay diagnostics and current packet context";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        context: Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.packet_save_context.yes",
            context
        )
    }
}

pub(super) struct ShortPacketPolicy;
impl Decision for ShortPacketPolicy {
    type Operand = bool;
    type Output = bool;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.0e33f035cf90.1", REACHED);
    const FACTS: &'static str = "replay diagnostics policy selected for the reader";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        enabled: Self::Operand,
    ) -> bool {
        if enabled {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.packet_short_policy.yes",
                true
            )
        } else {
            false
        }
    }
}

pub(super) struct RestoreContext;
impl Decision for RestoreContext {
    type Operand = bool;
    type Output = bool;
    const ROW: RowKey<'static> = row(PACKET, "site.c7203d9b2106.1", REACHED);
    const FACTS: &'static str = "replay diagnostics policy selected for the reader";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        enabled: Self::Operand,
    ) -> bool {
        if enabled {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.packet_restore_context.yes",
                true
            )
        } else {
            false
        }
    }
}

pub(super) struct PacketEntryHook;
impl Decision for PacketEntryHook {
    type Operand = bool;
    type Output = bool;
    const ROW: RowKey<'static> = row(PACKET, "site.06d87241bf88.1", REACHED);
    const FACTS: &'static str = "run-all replay ledger hook installed by queue setup";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        enabled: Self::Operand,
    ) -> Self::Output {
        if enabled {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.packet_entry_hook.yes",
                true
            )
        } else {
            false
        }
    }
}

pub(super) struct PacketFinishPolicy;
impl Decision for PacketFinishPolicy {
    type Operand = bool;
    type Output = bool;
    const ROW: RowKey<'static> = row(PACKET, "site.6944bd7d2689.1", REACHED);
    const FACTS: &'static str = "run-all replay diagnostics policy selected at setup";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        enabled: Self::Operand,
    ) -> Self::Output {
        if enabled {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.packet_finish_policy.yes",
                true
            )
        } else {
            false
        }
    }
}

pub(super) struct PacketFinishHook;
impl Decision for PacketFinishHook {
    type Operand = bool;
    type Output = bool;
    const ROW: RowKey<'static> = row(PACKET, "site.6fa7259966bd.1", REACHED);
    const FACTS: &'static str = "run-all replay ledger hook installed by queue setup";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        enabled: Self::Operand,
    ) -> Self::Output {
        if enabled {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.packet_finish_hook.yes",
                true
            )
        } else {
            false
        }
    }
}

pub(super) struct ShortPacketReturn;
impl Decision for ShortPacketReturn {
    type Operand = ();
    type Output = Flow;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.5d610b9fd337.1", REACHED);
    const FACTS: &'static str = "short packet after the minimum-payload refusal";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        (): Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.short_packet_return.skip",
            Flow::Next
        )
    }
}

pub(super) struct IndirectVmidReturn;
impl Decision for IndirectVmidReturn {
    type Operand = ();
    type Output = Flow;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.5d610b9fd337.2", REACHED);
    const FACTS: &'static str = "nonzero INDIRECT_BUFFER VMID refusal";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        (): Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.indirect_vmid_return.skip",
            Flow::Next
        )
    }
}

pub(super) struct IndirectResumeReturn;
impl Decision for IndirectResumeReturn {
    type Operand = ();
    type Output = Flow;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.5d610b9fd337.3", REACHED);
    const FACTS: &'static str = "INDIRECT_BUFFER pre_resume refusal after the VMID gate";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        (): Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.indirect_resume_return.skip",
            Flow::Next
        )
    }
}

pub(super) struct IndirectChainReturn;
impl Decision for IndirectChainReturn {
    type Operand = (u64, u32);
    type Output = Flow;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.9d32976bb68a.1", REACHED);
    const FACTS: &'static str = "INDIRECT_BUFFER target and size in the chain arm";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        (base, words): Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.indirect_chain_return.chain",
            Flow::Chain(base, words)
        )
    }
}

pub(super) struct CondSkipReturn;
impl Decision for CondSkipReturn {
    type Operand = u32;
    type Output = Flow;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.9a5184a6180d.1", REACHED);
    const FACTS: &'static str = "COND_EXEC exec_count when the proved command-time word is zero";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        skip: Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.cond_skip_return.skip",
            Flow::Skip(skip)
        )
    }
}

pub(super) struct RewindTimeoutReturn;
impl Decision for RewindTimeoutReturn {
    type Operand = ();
    type Output = Flow;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.7dc54e1c2b6b.2", REACHED);
    const FACTS: &'static str = "native REWIND wait ended with the valid bit still clear";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        (): Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.rewind_timeout_return.stop",
            Flow::Stop
        )
    }
}

pub(super) struct RewindInterruptedReturn;
impl Decision for RewindInterruptedReturn {
    type Operand = ();
    type Output = Flow;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.8f61b3a5d2ab.1", REACHED);
    const FACTS: &'static str = "native REWIND wait stopped on an unavailable CPU read";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        (): Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.rewind_interrupted_return.stop",
            Flow::Stop
        )
    }
}

pub(super) struct RewindWait;
impl Decision for RewindWait {
    type Operand = Option<bool>;
    type Output = Option<bool>;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.bfda43e2761e.1", REACHED);
    const FACTS: &'static str = "native REWIND wait result, including interruption";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        result: Self::Operand,
    ) -> Self::Output {
        match result {
            Some(true) => rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.rewind_wait.ready",
                Some(true)
            ),
            Some(false) => rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.rewind_wait.budget",
                Some(false)
            ),
            None => rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.rewind_wait.unreadable",
                None
            ),
        }
    }
}

pub(super) enum IndexedWrite {
    Register,
    Instances,
    Refused(u32),
}

pub(super) struct UconfigIndex;
impl Decision for UconfigIndex {
    type Operand = u32;
    type Output = IndexedWrite;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.e8a93c1abea0.1", OPERANDS);
    const FACTS: &'static str = "SET_UCONFIG_REG_INDEX ordinal 2 after the reserved-bit gate";
    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        index: Self::Operand,
    ) -> Self::Output {
        match index {
            0 | 2 => rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.uconfig_index.register",
                IndexedWrite::Register
            ),
            3 => rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.uconfig_index.instances",
                IndexedWrite::Instances
            ),
            other => rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.uconfig_index.refused",
                IndexedWrite::Refused(other)
            ),
        }
    }
}

/// The three source classes are exhaustive: the read proof is requested only
/// if the mapped lookup succeeds, and that proof has exactly two outcomes.
pub(super) enum CondReadiness {
    Unmapped,
    Unproved,
    Readable,
}

pub(super) struct CondRead;
impl Decision for CondRead {
    type Operand = Option<bool>;
    type Output = CondReadiness;
    const ROW: RowKey<'static> = row(
        PACKET_BODY,
        "reader.control",
        "applicable stage or decoded packet",
    );
    const FACTS: &'static str = "COND_EXEC command-time host mapping and CPU read proof";

    fn input_shape(proof: &Self::Operand) -> (&'static str, &'static str, Provenance) {
        let class = match proof {
            None => "unmapped",
            Some(false) => "mapped_unproved",
            Some(true) => "mapped_readable",
        };
        (
            "cond_readability",
            class,
            Provenance::Varied {
                domain: "COND_EXEC host mappings and CPU read proof",
                representative: class,
                preserved: "decoded address, extent and control effect",
            },
        )
    }

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        proof: Self::Operand,
    ) -> Self::Output {
        match proof {
            None => rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.cond_read.unmapped",
                CondReadiness::Unmapped
            ),
            Some(false) => rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.cond_read.unproved",
                CondReadiness::Unproved
            ),
            Some(true) => rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.cond_read.readable",
                CondReadiness::Readable
            ),
        }
    }
}

/// COND_EXEC reads one u32. All nonzero words advance the native walk; zero
/// alone uses exec_count. Mapping and proof are established before this input.
pub(super) enum CondWordInput {
    Observed(u32),
    Representative(u32),
}

impl CondWordInput {
    #[inline(always)]
    fn word(&self) -> u32 {
        match *self {
            Self::Observed(word) | Self::Representative(word) => word,
        }
    }
}

pub(super) struct CondWord;
impl Decision for CondWord {
    type Operand = CondWordInput;
    type Output = bool;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.5e1b69cf6803.1", OPERANDS);
    const FACTS: &'static str = "mapped and proved COND_EXEC dword";

    fn input_shape(input: &CondWordInput) -> (&'static str, &'static str, Provenance) {
        let class = if input.word() == 0 { "zero" } else { "nonzero" };
        let (scenario, preserved) = match input {
            CondWordInput::Observed(_) => {
                ("cond_word", "command dwords, host address and read proof")
            }
            CondWordInput::Representative(_) => (
                "cond_word_if_readable",
                "command dwords and address; real predicate bytes remain unresolved",
            ),
        };
        (
            scenario,
            class,
            Provenance::Varied {
                domain: "every u32 value of the COND_EXEC predicate word",
                representative: class,
                preserved,
            },
        )
    }

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        input: CondWordInput,
    ) -> bool {
        if input.word() == 0 {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.cond_word.zero",
                true
            )
        } else {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.cond_word.nonzero",
                false
            )
        }
    }
}

/// PAYLOAD_MIN assigns 0 to each draw and dispatch opcode. Every unsigned
/// extent fits such a minimum, so only a non-draw/dispatch reaches this gate.
pub(super) struct ShortDraw;
impl Decision for ShortDraw {
    type Operand = u32;
    type Output = bool;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.dcc480a36634.1", REACHED);
    const FACTS: &'static str = "opcode of an actual minimum-payload refusal";

    fn input_shape(_: &u32) -> (&'static str, &'static str, Provenance) {
        (
            "short_packet_opcode",
            "failed_shared_minimum",
            Provenance::Varied {
                domain: "all type-3 opcodes with a short payload",
                representative: "native PM4 packet rejected by PAYLOAD_MIN",
                preserved: "fetched opcode and payload extent",
            },
        )
    }

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, opcode: u32) -> bool {
        if super::draw_or_dispatch(opcode) {
            true
        } else {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.short_draw.non_draw",
                false
            )
        }
    }
}
pub(super) struct NestedEmptyReturn;
impl Decision for NestedEmptyReturn {
    type Operand = ();
    type Output = ();
    const ROW: RowKey<'static> = row(NESTED, "site.3175aa268d35.1", REACHED);
    const FACTS: &'static str = "INDIRECT_BUFFER or AGC BRANCH empty nested target";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        (): Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.nested_empty_return.taken",
            ()
        )
    }
}

pub(super) struct NestedDepthReturn;
impl Decision for NestedDepthReturn {
    type Operand = ();
    type Output = ();
    const ROW: RowKey<'static> = row(NESTED, "site.3175aa268d35.2", REACHED);
    const FACTS: &'static str = "native nested-buffer depth refusal";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        (): Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.nested_depth_return.taken",
            ()
        )
    }
}

pub(super) struct PrivateInvocation;
impl Decision for PrivateInvocation {
    type Operand = (u32, u64);
    type Output = (u32, u64);
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.4a68d262f9e8.1", REACHED);
    const FACTS: &'static str = "opcode and argument count from the admitted AGC wrapper";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        invocation: Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.private_invocation.taken",
            invocation
        )
    }
}

pub(super) struct ContextWrite;
impl Decision for ContextWrite {
    type Operand = u32;
    type Output = u32;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.ded360017975.1", REACHED);
    const FACTS: &'static str = "SET_CONTEXT_REG ordinal 2 in the regular write arm";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        first: Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.context_write.taken",
            first
        )
    }
}

pub(super) struct ShaderWrite;
impl Decision for ShaderWrite {
    type Operand = u32;
    type Output = u32;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.ded360017975.2", REACHED);
    const FACTS: &'static str = "SET_SH_REG ordinal 2 in the regular write arm";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        first: Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.shader_write.taken",
            first
        )
    }
}

pub(super) struct UconfigWrite;
impl Decision for UconfigWrite {
    type Operand = u32;
    type Output = u32;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.ded360017975.3", REACHED);
    const FACTS: &'static str = "SET_UCONFIG_REG ordinal 2 in the regular write arm";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        first: Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.uconfig_write.taken",
            first
        )
    }
}

pub(super) struct OtherEvent;
impl Decision for OtherEvent {
    type Operand = ();
    type Output = bool;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.ded360017975.4", REACHED);
    const FACTS: &'static str = "EVENT_WRITE type after the three named alternatives";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        (): Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.other_event.taken",
            false
        )
    }
}

pub(super) struct GraphicsBase;
impl Decision for GraphicsBase {
    type Operand = u64;
    type Output = u64;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.ded360017975.5", REACHED);
    const FACTS: &'static str = "SET_BASE address in the graphics argument branch";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        base: Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.graphics_base.taken",
            base
        )
    }
}

pub(super) struct UnknownBases;
impl Decision for UnknownBases {
    type Operand = ();
    type Output = u8;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.ded360017975.6", REACHED);
    const FACTS: &'static str =
        "SET_BASE request rejected by both supported argument and DMA base routes";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        (): Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.unknown_bases.taken",
            3
        )
    }
}

pub(super) struct WaitWord;
impl Decision for WaitWord {
    type Operand = bool;
    type Output = bool;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.b7c76f876af5.1", REACHED);
    const FACTS: &'static str = "WAIT_REG_MEM opcode, selection of dword wait";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        wide: Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.wait_word.taken",
            wide
        )
    }
}

pub(super) struct WaitDoubleword;
impl Decision for WaitDoubleword {
    type Operand = bool;
    type Output = bool;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.12a361a299e5.1", REACHED);
    const FACTS: &'static str = "WAIT_REG_MEM64 opcode, selection of doubleword wait";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        wide: Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.wait_doubleword.taken",
            wide
        )
    }
}

pub(super) struct CondMappedRead;
impl Decision for CondMappedRead {
    type Operand = u64;
    type Output = u64;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.ded360017975.7", REACHED);
    const FACTS: &'static str = "COND_EXEC target address admitted by the host mapping lookup";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        address: Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.cond_mapped_read.taken",
            address
        )
    }
}

const COND_READ_PROOF: &str = "cond_exec_word_cpu_read_proved";
const SHORT_HOOK_PROOF: &str = "replay_queue_installs_reader_hook";

pub(super) enum CondProof {
    Observed(bool),
    Supplied,
}

impl CondProof {
    #[inline(always)]
    fn available(&self) -> bool {
        match *self {
            Self::Observed(result) => result,
            Self::Supplied => true,
        }
    }

    fn evidence(&self) -> (&'static str, &'static str, Provenance) {
        match self {
            Self::Observed(_) => (
                "recorded_packet",
                "command_inputs",
                Provenance::Exact {
                    facts: "native host result for the mapped predicate address",
                },
            ),
            Self::Supplied => (
                "cond_read_proof_supplied",
                "mapped_address",
                Provenance::Premise {
                    missing: COND_READ_PROOF,
                    preserved: "mapped address, COND_EXEC layout and exec_count; predicate bytes unresolved",
                },
            ),
        }
    }
}

pub(super) struct CondVisible;
impl Decision for CondVisible {
    type Operand = CondProof;
    type Output = bool;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.9e0703000fcb.1", OPERANDS);
    const FACTS: &'static str = "native COND_EXEC operand visibility";

    fn input_shape(input: &CondProof) -> (&'static str, &'static str, Provenance) {
        input.evidence()
    }

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, input: CondProof) -> bool {
        if input.available() {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.cond_visible.readable",
                true
            )
        } else {
            false
        }
    }
}

pub(super) struct CondProofStop;
impl Decision for CondProofStop {
    type Operand = CondProof;
    type Output = Option<Flow>;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.7dc54e1c2b6b.1", REACHED);
    const FACTS: &'static str = "native COND_EXEC operand visibility used at stop decision";

    fn input_shape(input: &CondProof) -> (&'static str, &'static str, Provenance) {
        input.evidence()
    }

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        input: CondProof,
    ) -> Option<Flow> {
        if input.available() {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.cond_proof_stop.continue",
                None
            )
        } else {
            Some(Flow::Stop)
        }
    }
}

pub(super) enum ShortFinding {
    Observed(bool),
    Supplied,
}

pub(super) struct ShortPacketHook;
impl Decision for ShortPacketHook {
    type Operand = ShortFinding;
    type Output = bool;
    const ROW: RowKey<'static> = row(PACKET_BODY, "site.ef902f56511f.1", REACHED);
    const FACTS: &'static str = "run-all replay queue's actual reader hook";

    fn input_shape(input: &ShortFinding) -> (&'static str, &'static str, Provenance) {
        match input {
            ShortFinding::Observed(_) => (
                "recorded_packet",
                "command_inputs",
                Provenance::Exact { facts: Self::FACTS },
            ),
            ShortFinding::Supplied => (
                "short_packet_hook_supplied",
                "replay_queue_hook",
                Provenance::Premise {
                    missing: SHORT_HOOK_PROOF,
                    preserved: "short CP opcode and its original refusal",
                },
            ),
        }
    }

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        input: ShortFinding,
    ) -> bool {
        if matches!(input, ShortFinding::Observed(true) | ShortFinding::Supplied) {
            rdna::decide!(
                P,
                evaluation,
                "translation.reader.packet.short_packet_hook.installed",
                true
            )
        } else {
            false
        }
    }
}
