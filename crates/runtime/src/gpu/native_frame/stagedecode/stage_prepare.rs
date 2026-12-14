//! Native graphics stage order, shared by the engine and the replay operand provider.

use super::*;

pub(super) fn addresses(regs: &Regs) -> (u64, u64) {
    (program_addr(sh(regs, ES_PGM_LO), sh(regs, ES_PGM_HI)),
     program_addr(sh(regs, PS_PGM_LO), sh(regs, PS_PGM_HI)))
}

#[inline]
pub(super) fn register_pair<T, E>(
    vs: u64, ps: u64, mut register: impl FnMut(StageKind, u64) -> Result<T, E>,
) -> Result<(T, T), E> {
    let vertex = register(StageKind::Vertex, vs)?;
    let pixel = register(StageKind::Fragment, ps)?;
    Ok((vertex, pixel))
}

#[inline]
pub(super) fn note_pair(
    vertex: (u64, u64), pixel: Option<(u64, u64)>,
    mut note: impl FnMut(StageKind, (u64, u64), Option<(u64, u64)>) -> Result<(), &'static str>,
) -> Result<(), &'static str> {
    note(StageKind::Vertex, vertex, None)?;
    if let Some(pixel) = pixel {
        note(StageKind::Fragment, pixel, Some(vertex))?;
    }
    Ok(())
}

/// These methods select the operand provider and the corresponding seal policy.
/// Only pre, post and pair decide which operations run after a refusal.
pub(super) trait Operands {
    type Facts: AsRef<Facts>;
    type Lowered;
    type Stage;

    fn spec(&mut self, kind: StageKind, regs: &Regs, instance: Option<u16>) -> Result<Spec, Refuse>;
    fn program(&mut self, kind: StageKind, mem: &StageMem<'_>, addr: u64) -> Result<Arc<Code>, Refuse>;
    fn declaration(&mut self, regs: &Regs, code: &Code, spec: &mut Spec);
    fn plan(&mut self, code: &Code, spec: &Spec) -> Result<Arc<Planned>, Refuse>;
    fn facts(&mut self, regs: &Regs, mem: &StageMem<'_>, code: &Code, planned: &Planned, user: &[u32], addr: u64, spec: &Spec) -> Result<Self::Facts, Refuse>;
    fn pops_precedence(&mut self, code: &Code, spec: &Spec, reason: Refuse) -> Refuse;
    fn resource_spec(&mut self, planned: &Planned, facts: &Self::Facts, spec: &mut Spec) -> Result<(), Refuse>;
    fn finish_spec(&mut self, regs: &Regs, code: &Code, planned: &Planned, facts: &Self::Facts, spec: &mut Spec) -> Result<(), Refuse>;
    fn lower(&mut self, code: &Code, plan: &Arc<Plan>, spec: Spec, facts: &Self::Facts) -> Result<Self::Lowered, Refuse>;
    fn payload(&mut self, facts: &Self::Facts) -> Result<SgprBlock, Refuse>;
    fn stage(code: Arc<Code>, planned: Arc<Planned>, lowered: Self::Lowered, facts: Self::Facts, payload: SgprBlock) -> Self::Stage;
}

#[inline]
pub(super) fn pre<O: Operands>(
    ops: &mut O, kind: StageKind, regs: &Regs, mem: &StageMem<'_>, addr: u64, instance: Option<u16>,
) -> Result<Pre<O::Facts>, Refuse> {
    let mut spec = ops.spec(kind, regs, instance)?;
    let user_base = if kind == StageKind::Vertex { GS_USER_DATA } else { PS_USER_DATA };
    let code = ops.program(kind, mem, addr)?;
    ops.declaration(regs, &code, &mut spec);
    let planned = ops.plan(&code, &spec).map_err(|reason| ops.pops_precedence(&code, &spec, reason))?;
    let mut words = [0u32; 32];
    let user = stage_user_words(regs, user_base, spec.user_sgprs, &planned.plan, &mut words);
    let facts = ops.facts(regs, mem, &code, &planned, user, addr, &spec)
        .map_err(|reason| ops.pops_precedence(&code, &spec, reason))?;
    let decoded = facts.as_ref();
    spec.resources = decoded.spec_resources.clone();
    // An empty descriptor table takes the bindless form and its null descriptor.
    if uses_empty_table(&decoded.stood) {
        spec.bindless = true;
    }
    NativeStages::<super::super::images::NoDiag>::depth_views(mem, &planned, &decoded.resources, &mut spec);
    ops.resource_spec(&planned, &facts, &mut spec)?;
    ops.finish_spec(regs, &code, &planned, &facts, &mut spec)?;
    Ok(Pre { code, planned, spec, facts })
}

#[inline]
pub(super) fn post<O: Operands>(ops: &mut O, pre: Pre<O::Facts>) -> Result<O::Stage, Refuse> {
    let Pre { code, planned, spec, facts } = pre;
    let lowered = ops.lower(&code, &planned.plan, spec, &facts)?;
    let payload = ops.payload(&facts)?;
    Ok(O::stage(code, planned, lowered, facts, payload))
}

#[inline]
pub(super) fn pair<O: Operands>(
    ops: &mut O, regs: &Regs, mem: &StageMem<'_>, vs: u64, ps: u64, instance: Option<u16>,
) -> Result<(O::Stage, Option<O::Stage>), Refuse> {
    let vertex = pre(ops, StageKind::Vertex, regs, mem, vs, instance)?;
    let pixel = if ps != 0 { Some(pre(ops, StageKind::Fragment, regs, mem, ps, None)?) } else { None };
    let vertex = post(ops, vertex)?;
    let pixel = match pixel {
        Some(pixel) => Some(post(ops, pixel)?),
        None => None,
    };
    Ok((vertex, pixel))
}

/// A descriptor refusal ends pre immediately. Scalar errors are saved for
/// post, where native lowering has refusal precedence over the payload.
#[inline]
pub(super) fn read_facts(
    resolve: impl FnOnce() -> Result<close_seal::ResolvedResources, Refuse>,
    scalar: impl FnOnce() -> Result<SgprBlock, Refuse>,
) -> Result<Facts, Refuse> {
    let (spec_resources, resources, gpu) = resolve()?;
    let sgpr = scalar();
    Ok(Facts { spec_resources, resources, gpu, sgpr, reads: Vec::new(), stood: Vec::new() })
}

/// The engine's operand provider. `watch` is the range survey of a replay
/// (the unit when the engine prepares a draw) and `lower` the lowering route.
pub(super) struct Native<'a, C: Census, W: Watch, L> {
    stages: &'a mut NativeStages<C>,
    watch: W,
    lower: &'a mut L,
}

impl<'a, C: Census, W: Watch, L> Native<'a, C, W, L> {
    #[inline]
    pub(super) fn new(stages: &'a mut NativeStages<C>, watch: W, lower: &'a mut L) -> Self {
        Self { stages, watch, lower }
    }
}

impl<C: Census, W: Watch, L: FnMut(&Code, &Plan, &Spec, bool) -> Result<translate::R<Output>, Refuse>> Operands for Native<'_, C, W, L> {
    type Facts = Arc<Facts>;
    type Lowered = Arc<Translated>;
    type Stage = NativeStage;

    #[inline]
    fn spec(&mut self, kind: StageKind, regs: &Regs, instance: Option<u16>) -> Result<Spec, Refuse> {
        if self.watch.seals_ranges() {
            self.watch.stage(if matches!(kind, StageKind::Vertex) { "vertex" } else { "pixel" });
        }
        if predicate::vertex(kind).passes() {
            predicate::initial_spec(self.stages.vertex_spec(regs, instance), true).0
        } else {
            predicate::initial_spec(self.stages.pixel_spec(regs), false).0
        }
    }

    #[inline]
    fn program(&mut self, _: StageKind, mem: &StageMem<'_>, addr: u64) -> Result<Arc<Code>, Refuse> {
        stage_program_sealed(self.stages.program(mem, addr))
    }

    #[inline]
    fn declaration(&mut self, regs: &Regs, code: &Code, spec: &mut Spec) {
        self.stages.declare_stage_with(regs, code, spec, field_seal::native_field);
    }

    #[inline]
    fn plan(&mut self, code: &Code, spec: &Spec) -> Result<Arc<Planned>, Refuse> {
        let base = plan_base(spec, self.stages.tess_domain);
        super::super::issue::allwhy::what_if::wifrange::evaluate_range!(
            self.watch, "stagedecode/stage_prepare.rs::Native::plan", "binding.plan",
            "registered graphics program and adopted user SGPR allocation",
            NativeStages::<C>::plan_evaluated, &mut *self.stages, code, spec.user_sgprs, base)
    }

    #[inline]
    fn facts(&mut self, _: &Regs, mem: &StageMem<'_>, code: &Code, planned: &Planned, user: &[u32], addr: u64, spec: &Spec) -> Result<Self::Facts, Refuse> {
        use super::super::issue::allwhy::what_if::wiftrans_stage as site;
        let base = plan_base(spec, self.stages.tess_domain);
        let facts = self.stages.facts_with(mem, code, planned, user, addr, (spec.user_sgprs, base), self.watch);
        let facts = predicate::result(translation_decision!(Resources, facts, Result::is_ok), site::PRE_FACTS).0?;
        self.stages.stand_now.extend(facts.stood.iter().copied());
        Ok(facts)
    }

    #[inline]
    fn pops_precedence(&mut self, code: &Code, spec: &Spec, reason: Refuse) -> Refuse {
        close_seal::preserve_pops(&mut rdna::seal::Evaluation::off(), &code.insts, spec, reason)
    }

    #[inline]
    fn resource_spec(&mut self, planned: &Planned, facts: &Self::Facts, spec: &mut Spec) -> Result<(), Refuse> {
        stage_resource_spec(planned, facts, spec)
    }

    #[inline]
    fn finish_spec(&mut self, regs: &Regs, code: &Code, planned: &Planned, _: &Self::Facts, spec: &mut Spec) -> Result<(), Refuse> {
        self.stages.finish_stage_spec_observed_with::<false>(regs, code, planned, spec, |_, _| {}, self.watch)
    }

    #[inline]
    fn lower(&mut self, code: &Code, plan: &Arc<Plan>, mut spec: Spec, facts: &Self::Facts) -> Result<Self::Lowered, Refuse> {
        // A tessellation draw's domain program is stored as the tessellation evaluation stage only (`file_tess_eval_spec`): the vertex form with the stage changed.
        if self.stages.tess_domain && spec.stage == StageKind::Vertex {
            spec.stage = StageKind::TessEval;
            spec.bindless = true;
        }
        translation_input!(Lowered, translation_decision!(PostTranslation,
            self.stages.translation_with(code, plan, spec, facts.stood.is_empty(), self.lower), Result::is_ok), |_| {
                Some(translation_checks::Input::Premise(translation_checks::LOWERING_PREMISE))
            })
    }

    #[inline]
    fn payload(&mut self, facts: &Self::Facts) -> Result<SgprBlock, Refuse> {
        stage_payload(facts.sgpr.clone())
    }

    #[inline]
    fn stage(code: Arc<Code>, planned: Arc<Planned>, tr: Self::Lowered, facts: Self::Facts, payload: SgprBlock) -> Self::Stage {
        NativeStage { table_layouts: planned.table_layouts.clone(), code, tr, resources: facts.resources.clone(),
            reads: facts.reads.clone(), sgpr_data: payload.words, loads: payload.loads, gpu: facts.gpu.clone() }
    }
}

use super::super::issue::{allwhy::what_if::wifrange::Capture, seam::BookRef};

/// The range study can describe available operands under a geometry-binding
/// premise. Its watch forwards survey visits without native branch identity.
#[derive(Clone, Copy)]
struct ResearchRanges<'a, 's>(&'a Capture<'s>);

impl Watch for ResearchRanges<'_, '_> {
    const ENABLED: bool = true;

    fn stage(self, stage: &'static str) {
        self.0.stage(stage);
        self.0.set_context("conditional_research_geometry_stage_binding");
    }

    fn record(self, rule: R, part: u8, outcome: RangeOutcome, value: Option<u64>, reason: Option<&'static str>) {
        self.0.record(rule, part, outcome, value, reason);
    }

    fn user_proven(self, index: usize) -> bool { self.0.user_proven(index) }
    fn user_mask(self, mask: u32) { self.0.user_mask(mask); }
    fn resource(self, index: usize) { self.0.resource(index); }
    fn row(self, index: u64) { self.0.row(index); }
    fn writer(self, blocked: bool, range: GuestRange, unrun: Option<BookRef<'_>>, blanket: bool) {
        self.0.writer(blocked, range, unrun, blanket);
    }
}

pub(super) fn study_binding_ranges<C: Census>(
    stages: &NativeStages<C>, regs: &Regs, mem: &StageMem<'_>, unrun: Option<BookRef<'_>>, capture: &Capture<'_>,
) {
    use super::super::regs::Space;
    let watch = ResearchRanges(capture);
    let mut registered = [None; 2];
    for (index, (stage, pgm, rsrc, data, base)) in [
        ("vertex", ES_PGM_LO, GS_RSRC2, GS_USER_DATA, NGG_USER_BASE),
        ("pixel", PS_PGM_LO, PS_RSRC2, PS_USER_DATA, 0),
    ].into_iter().enumerate() {
        watch.stage(stage);
        if !predicate::program_proof(regs, pgm).passes() {
            watch.unknown(R::ResourcePlan, "stage_program_address_unproved");
            continue;
        }
        let addr = program_addr(sh(regs, pgm), sh(regs, pgm + 1));
        if stage == "pixel" && addr == 0 {
            watch.record(R::ResourcePlan, 0, RangeOutcome::NotApplicable("pixel_stage_disabled"), None, None);
            continue;
        }
        let mut lookup = None;
        let object = register_with(addr, |addr| {
            let (object, program_lookup) = stages.inspect_object(addr).ok_or("stage_program_registration_unproved")?;
            lookup = Some(program_lookup);
            outcome_seal::adopt_object(&mut rdna::seal::Evaluation::off(), object)
        });
        if let Err(name) = object {
            watch.unknown(R::ResourcePlan, name);
            return;
        }
        registered[index] = Some((stage, addr, lookup, rsrc, data, base));
    }
    for (stage, addr, lookup, rsrc, data, base) in registered.into_iter().flatten() {
        watch.stage(stage);
        let lookup = lookup.unwrap_or_else(|| stages.registry.lookup(addr));
        let code = match stages.observe_program(mem, addr, lookup) {
            Ok(code) => code,
            Err(name) => {
                watch.unknown(R::ResourcePlan, name);
                return;
            }
        };
        if !predicate::user_count_proof(regs, rsrc).passes() {
            watch.unknown(R::ResourcePlan, "stage_sgpr_count_unproved");
            return;
        }
        let count = user_count(sh(regs, rsrc));
        let key = (code.hash, count, base);
        let planned = match stages.plans.get(&key).cloned().unwrap_or_else(|| NativeStages::<C>::make_plan(&code, count, base)) {
            Ok(planned) => planned,
            Err(name) => {
                watch.unknown(R::ResourcePlan, name);
                return;
            }
        };
        watch.assumed(R::ResourcePlan, 0, true, "stage_program_and_user_sgpr_count_are_proven", Some(count.into()), None);
        // A plan that names the user data address reads the two address registers as the stage's last user words (`stage_user_words`).
        let user_addr = planned.plan.user_addr;
        let words = if user_addr { 32 } else { u32::from(count) };
        let mask = (0..words).filter(|&i| i < u32::from(count) || i >= u32::from(rdna::analysis::USER_ADDR))
            .filter(|&i| regs.proven(Space::Sh, user_register(data, i, user_addr))).fold(0, |mask, i| mask | (1 << i));
        watch.user_mask(mask);
        let mut buf = [0u32; 32];
        let user = stage_user_words(regs, data, count, &planned.plan, &mut buf);
        let guest = super::super::guest::GuestReader::<false, _> {
            arena: mem.arena, stale: &Default::default(), unrun, blanket: false, log: None, sub: mem.sub, lax: None, watch,
        };
        if read_facts(
            || stages.resolve(&guest, &planned, user, addr, &mut (), &mut Vec::new(), None, None),
            || NativeStages::<C>::sgpr_block(&guest, &planned.plan, user, addr, None),
        ).is_err() {
            return;
        }
    }
}
