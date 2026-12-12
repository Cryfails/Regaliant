//! Decisions used by stage preparation and replay on the same operands.

use super::{Census, Refuse, Regs, Spec, pops_translation_refusal, targets};
use rdna::seal::{Evaluation, EvaluationPolicy};

#[inline(always)]
fn check_context<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, regs: &Regs, addr: u32,
) -> Option<u32> {
    if regs.proven_addr(addr) {
        return rdna::decide!(P, evaluation, "translation.stage.context.proved", Some(targets::ctx(regs, addr)));
    }
    rdna::decide!(P, evaluation, "translation.stage.context.unproved", None)
}

#[inline(always)]
pub(super) fn adopt_context<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, regs: &Regs, addr: u32,
) -> Option<u32> {
    let word = check_context(evaluation, regs, addr);
    rdna::consume_decision!(P, evaluation, "translation.stage.context.consume", word)
}

#[inline(always)]
fn check_atomic<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, inst: &rdna::Inst) -> bool {
    // AMD RDNA2 ISA MUBUF and GLOBAL opcode tables. This is the subset
    // used by the stage's buffer/global atomic binding selection.
    if inst.name().is_some_and(|name| name.starts_with("buffer_atomic_") || name.starts_with("global_atomic_")) {
        return rdna::decide!(P, evaluation, "translation.stage.buffer_atomic.selected", true);
    }
    rdna::decide!(P, evaluation, "translation.stage.buffer_atomic.other", false)
}

#[inline(always)]
pub(super) fn adopt_atomic<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, inst: &rdna::Inst) -> bool {
    let selected = check_atomic(evaluation, inst);
    rdna::consume_decision!(P, evaluation, "translation.stage.buffer_atomic.consume", selected)
}

#[inline(always)]
fn check_census<const COUNT: bool, C: Census, P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>) -> bool {
    if COUNT && C::ENABLED {
        return true;
    }
    rdna::decide!(P, evaluation, "translation.stage.pixel_census.skip", false)
}

#[inline(always)]
pub(super) fn adopt_census<const COUNT: bool, C: Census, P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>) -> bool {
    let enabled = check_census::<COUNT, C, P>(evaluation);
    rdna::consume_decision!(P, evaluation, "translation.stage.pixel_census.consume", enabled)
}

#[inline(always)]
fn check_pops<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, insts: &[rdna::Inst], spec: &Spec,
) -> Option<Refuse> {
    match rdna::translate::pops::delivery_mask(insts, spec).err().as_deref().and_then(pops_translation_refusal) {
        Some(refusal) => rdna::decide!(P, evaluation, "translation.stage.pops_precedence.named", Some(refusal)),
        None => rdna::decide!(P, evaluation, "translation.stage.pops_precedence.original", None),
    }
}

#[inline(always)]
pub(super) fn adopt_pops<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, insts: &[rdna::Inst], spec: &Spec,
) -> Option<Refuse> {
    let refusal = check_pops(evaluation, insts, spec);
    rdna::consume_decision!(P, evaluation, "translation.stage.pops_precedence.consume", refusal)
}

#[inline]
pub(super) fn preserve_pops<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, insts: &[rdna::Inst], spec: &Spec, original: Refuse,
) -> Refuse {
    #[cfg(test)]
    use super::translation_checks;
    translation_input!(PopsPrecedence,
        translation_decision!(PopsPrecedence, adopt_pops(evaluation, insts, spec), Option::is_none),
        |_| Some(translation_checks::Input::Premise(translation_checks::POPS_PREMISE))
    ).unwrap_or(original)
}

pub(super) type ResolvedResources = (Vec<super::ResSpec>, Vec<super::Resolved>, Vec<super::GpuRes>);

#[inline(always)]
fn check_resources<C: Census, P: EvaluationPolicy, S: super::TableCounter>(
    evaluation: &mut Evaluation<'_, P>, stages: &super::NativeStages<C>, guest: &super::super::guest::GuestReader<'_, false, impl super::Watch>,
    plan: &super::Planned, user: &[u32], addr: u64, table_extents: &mut S, stood: &mut Vec<super::StandIn>,
) -> Result<ResolvedResources, Refuse> {
    match stages.resolve(guest, plan, user, addr, table_extents, stood, None, None) {
        Ok(resources) => rdna::decide!(P, evaluation, "translation.stage.resolve_resources.accepted", Ok(resources)),
        Err(reason) => rdna::decide!(P, evaluation, "translation.stage.resolve_resources.refused", Err(reason)),
    }
}

#[inline(always)]
pub(super) fn adopt_resources<C: Census, P: EvaluationPolicy, S: super::TableCounter>(
    evaluation: &mut Evaluation<'_, P>, stages: &super::NativeStages<C>, guest: &super::super::guest::GuestReader<'_, false, impl super::Watch>,
    plan: &super::Planned, user: &[u32], addr: u64, table_extents: &mut S, stood: &mut Vec<super::StandIn>,
    select: impl FnOnce(&Result<ResolvedResources, Refuse>, &mut Vec<super::StandIn>)
        -> (Option<Result<ResolvedResources, Refuse>>, bool),
) -> (Result<ResolvedResources, Refuse>, bool) {
    let result = check_resources(evaluation, stages, guest, plan, user, addr, table_extents, stood);
    let (replacement, exact) = select(&result, stood);
    if let Some(replacement) = replacement {
        return (replacement, true);
    }
    if P::SEALED_EVALUATION && !exact {
        return (result, false);
    }
    (consume_resources(evaluation, result), false)
}

#[inline(always)]
fn consume_resources<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, result: Result<ResolvedResources, Refuse>,
) -> Result<ResolvedResources, Refuse> {
    rdna::consume_decision!(P, evaluation, "translation.stage.resolve_resources.consume", result)
}

pub(super) enum PostRefusal {
    Lowering(String),
    Offer { output: super::Output, reason: Refuse },
}

#[inline(always)]
fn check_post<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, inputs: super::lowering_seal::Inputs<'_>,
    lower: impl FnOnce() -> Result<super::Output, String>,
    offers: impl FnOnce() -> (Option<&'a crate::gpu::offer::Offer>, Option<&'a crate::gpu::offer::Offer>),
) -> Result<super::Output, PostRefusal> {
    let output = match lower() {
        Ok(output) => output,
        Err(reason) => return rdna::decide!(P, evaluation, "translation.stage.post.lowering_refused", Err(PostRefusal::Lowering(reason))),
    };
    let (shader, physical) = offers();
    match super::stage_translation_offer(&output.spirv, inputs.spec.stage, inputs.plan, shader, physical) {
        Ok(()) => rdna::decide!(P, evaluation, "translation.stage.post.accepted", Ok(output)),
        Err(reason) => rdna::decide!(P, evaluation, "translation.stage.post.offer_refused", Err(PostRefusal::Offer { output, reason })),
    }
}

#[inline(always)]
pub(super) fn adopt_post<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, inputs: super::lowering_seal::Inputs<'_>,
    observe: Option<impl FnMut(rdna::translate::what_if::Visit)>,
    offers: impl FnOnce() -> (Option<&'a crate::gpu::offer::Offer>, Option<&'a crate::gpu::offer::Offer>),
) -> Result<super::Output, PostRefusal> {
    adopt_post_with(evaluation, inputs, || {
        super::lowering_seal::adopt_lowering(&mut Evaluation::off(), inputs, observe, |_| {})
    }, offers)
}

#[inline(always)]
pub(super) fn adopt_post_with<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, inputs: super::lowering_seal::Inputs<'_>,
    lower: impl FnOnce() -> Result<super::Output, String>,
    offers: impl FnOnce() -> (Option<&'a crate::gpu::offer::Offer>, Option<&'a crate::gpu::offer::Offer>),
) -> Result<super::Output, PostRefusal> {
    let result = check_post(evaluation, inputs, lower, offers);
    rdna::consume_decision!(P, evaluation, "translation.stage.post.consume", result)
}

use crate::gpu::native_frame::compute::At;
use rdna::seal::{Input, Occurrence, On, Provenance, RowKey, Run, WitnessBatch};

const PREREQ: &str = "reached reader or stage decision under the named prerequisites";
pub(super) const ATOMIC: RowKey<'static> = RowKey {
    family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/stagedecode.rs::translated",
    check: "site.5a348f3303c8.1", part: "0", prerequisite: PREREQ,
};
pub(super) const POPS: RowKey<'static> = RowKey {
    family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/stagedecode.rs::stage_pre",
    check: "site.ba3a5a28ad92.1", part: "0", prerequisite: PREREQ,
};
pub(super) const CENSUS: RowKey<'static> = RowKey {
    family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/stagedecode.rs::pixel_spec_with",
    check: "site.41880da2d790.1", part: "0", prerequisite: PREREQ,
};
pub(super) const PIXEL_INTERFACE: RowKey<'static> = RowKey {
    check: "site.cfad549d555e.1", ..CENSUS
};

pub(super) const RESOURCES: RowKey<'static> = RowKey {
    check: "site.8a05363d59c6.1", ..POPS
};
pub(super) const POST: RowKey<'static> = RowKey {
    owner: "crates/runtime/src/gpu/native_frame/stagedecode.rs::stage_post",
    check: "site.497449ba4551.1", ..POPS
};
pub(super) const RESOURCE_INPUT: Provenance = Provenance::Exact { facts: "native descriptor plan and proved user SGPRs" };
pub(super) const POST_INPUT: Provenance = Provenance::Exact { facts: "native stage plan, loaded program and recorded Vulkan offer" };

const UNPREPARED: RowKey<'static> = RowKey {
    family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/stagedecode/stage_prepare.rs::pair",
    check: "", part: "0", prerequisite: PREREQ,
};
pub(super) const CONTEXT: RowKey<'static> = RowKey {
    owner: "crates/runtime/src/gpu/native_frame/stagedecode/stage_prepare.rs::pre",
    check: "site.c049fb21eae8.1", ..UNPREPARED
};
pub(super) const PROGRAM_HALVES: RowKey<'static> = RowKey { check: "site.e0b6c2d747d7.1", ..UNPREPARED };
pub(super) const VS_OUTPUT: RowKey<'static> = RowKey { check: "site.57c7242be640.1", ..UNPREPARED };
pub(super) const USER_COUNT: RowKey<'static> = RowKey { check: "site.da28c560f34c.1", ..UNPREPARED };
pub(super) const USER_BLOCK: RowKey<'static> = RowKey { check: "site.8c015950d919.1", ..UNPREPARED };
pub(super) const USER_WORD: RowKey<'static> = RowKey {
    owner: "crates/runtime/src/gpu/native_frame/stagedecode.rs::stage_pre",
    check: "stage.user_sgpr", prerequisite: "slot in declared user data span", ..UNPREPARED
};

fn proof_input(row: RowKey<'static>) -> Provenance {
    let missing = match row {
        CONTEXT => "a stage register survey is applicable",
        PROGRAM_HALVES => "the stage is eligible for program address resolution",
        VS_OUTPUT => "the vertex program has been selected",
        USER_COUNT => "a program is available to plan for this stage",
        USER_BLOCK => "the resource register supplies a valid declared user count",
        USER_WORD => "the selected slot is within the declared user count",
        _ => unreachable!("unregistered stage proof guard"),
    };
    Provenance::Premise { missing, preserved: "the command-time register value and its proof bit" }
}

pub(super) fn replay_context(
    scope: &mut crate::gpu::native_frame::issue::allwhy::what_if::Scope, at: At, row: RowKey<'static>,
    regs: &Regs, addr: u32,
) -> Option<u32> {
    replay(scope, at, row, "register_proof", proof_input(row), |evaluation| adopt_context(evaluation, regs, addr))
        .unwrap_or_else(|| adopt_context(&mut Evaluation::off(), regs, addr))
}

pub(super) fn replay_proof(
    scope: &mut crate::gpu::native_frame::issue::allwhy::what_if::Scope, at: At, row: RowKey<'static>,
    field: super::field_seal::Field<'_>,
) -> bool {
    use super::field_seal::{adopt_field, native_field};
    replay(scope, at, row, "register_proof", proof_input(row), |evaluation| adopt_field(evaluation, field))
        .unwrap_or_else(|| native_field(field))
}

pub(super) fn trial<R>(
    batch: &mut WitnessBatch, run: Run, at: At, row: RowKey<'static>, class: &'static str,
    provenance: Provenance, visit: impl FnOnce(&mut Evaluation<'_, On>) -> R,
) -> R {
    let mut evaluation = Evaluation::<On>::begin(batch, || Input {
        row, scenario: "native_stage_close", class, run,
        occurrence: Occurrence { command: at.cmd(), version: at.submit, generation: at.packet },
        provenance, device_offer: 0, specialization: "native_stage_close",
    });
    visit(&mut evaluation)
}

pub(super) fn replay<R>(
    scope: &mut crate::gpu::native_frame::issue::allwhy::what_if::Scope,
    at: At, row: RowKey<'static>, class: &'static str, provenance: Provenance,
    visit: impl FnOnce(&mut Evaluation<'_, On>) -> R,
) -> Option<R> {
    use crate::gpu::native_frame::issue::allwhy::what_if::Policy;
    let run = scope.shader_checks.seal_run()?;
    Some(trial(On::seal_batch(scope), run, at, row, class, provenance, visit))
}

pub(super) fn atomic_class(inst: &rdna::Inst) -> &'static str {
    use rdna::Enc;
    match inst.enc {
        Enc::Mubuf => "mubuf",
        Enc::Global => "global",
        _ => "other",
    }
}

pub(super) const ATOMIC_INPUT: Provenance = Provenance::Exact { facts: "decoded instruction from the stage program" };

pub(super) const POPS_INPUT: Provenance = Provenance::Premise {
    missing: "stage plan or resource resolution has already refused",
    preserved: "decoded program and native POPS declaration",
};
pub(super) const CENSUS_INPUT: Provenance = Provenance::Exact {
    facts: "replay pixel specialization with COUNT=false",
};

pub(super) fn census_class<C: Census>() -> &'static str {
    if C::ENABLED { "with_census" } else { "without_census" }
}

pub(crate) fn census_domain_proof() -> crate::seal_audit::DomainProof<'static> {
    use super::super::{images::NoDiag, issue::allwhy::ReplayCensus};
    use crate::seal_audit::{Direction, DomainProof};
    const CLASSES: &[(&str, &str)] = &[
        ("native_stage_close", "with_census"),
        ("native_stage_close", "without_census"),
    ];
    const PREMISE: &str = "replay stage specialization uses COUNT=false";
    fn prove(classes: &[(&str, &str)], premises: &str) -> bool {
        classes == CLASSES && premises == PREMISE
            && !adopt_census::<false, NoDiag, _>(&mut Evaluation::off())
            && !adopt_census::<false, ReplayCensus, _>(&mut Evaluation::off())
            && adopt_census::<true, ReplayCensus, _>(&mut Evaluation::off())
    }
    DomainProof {
        row: CENSUS, direction: Direction::FailsForAll,
        predicate: "translation.stage.pixel_census", branch: "translation.stage.pixel_census.skip",
        source: "Replay stage policy and native census specialization",
        premises: PREMISE, classes: CLASSES,
        exclusion: "COUNT is false in both replay policy classes, so the guard cannot enter C::record",
        test: "stage_close_fixtures", executable: prove, earlier_stop: None, stop_inputs: &[],
    }
}

#[cfg(test)]
pub(crate) fn stage_close_fixtures() -> WitnessBatch {
    use super::*;
    use rdna::decode_program;

    let mut batch = WitnessBatch::default();
    let at = At { queue: 0, submit: 1, seq: 1, packet: 0 };
    let check = |batch: &mut WitnessBatch, words: &[u32], expected| {
        let insts = decode_program(words).unwrap();
        let inst = &insts[0];
        let mut plan = Plan::default();
        plan.inst_res.insert(inst.pc, (0, None));
        let selected = atomic_resources(&insts, &plan, |inst| {
            trial(batch, Run::Fixture, at, ATOMIC, atomic_class(inst), ATOMIC_INPUT,
                |eval| adopt_atomic(eval, inst))
        });
        assert_eq!(selected, atomic_resources(&insts, &plan, stage_atomic));
        assert_eq!(selected, if expected { &[0][..] } else { &[] }, "{inst:?}");
    };
    // AMD RDNA2 ISA MUBUF and GLOBAL opcode tables. Exercise every named
    // encoding, including both the 32-bit and 64-bit atomic groups.
    for &(op, name) in rdna::tables::MUBUF {
        check(&mut batch, &[0xe000_0000 | u32::from(op) << 18, 0],
            name.starts_with("buffer_atomic_"));
    }
    for &(op, name) in rdna::tables::GLOBAL {
        check(&mut batch, &[0xdc00_8000 | u32::from(op) << 18, 0],
            name.starts_with("global_atomic_"));
    }
    check(&mut batch, &[END_PGM], false);

    use super::field_seal::{adopt_field, native_field, Field};
    use super::super::regs::Space;
    for proven in [false, true] {
        let mut regs = Regs::unwritten();
        for (addr, row) in [(SPI_PS_IN_CONTROL, CONTEXT), (PA_CL_VS_OUT_CNTL, VS_OUTPUT)] {
            let (space, index) = Regs::resolve(addr).unwrap();
            let word = 0xa501_0204;
            if proven { regs.set(space, index, word); }
            assert_eq!(trial(&mut batch, Run::Fixture, at, row, "register_proof", proof_input(row),
                |eval| adopt_context(eval, &regs, addr)), proven.then_some(word));
        }
    }
    fn guard(batch: &mut WitnessBatch, at: At, row: RowKey<'static>, field: Field<'_>, expected: bool) {
        assert_eq!(trial(batch, Run::Fixture, at, row, "register_proof", proof_input(row),
            |eval| adopt_field(eval, field)), expected);
        assert_eq!(native_field(field), expected);
    }
    for (lo, rsrc, user) in [(ES_PGM_LO, GS_RSRC2, GS_USER_DATA), (PS_PGM_LO, PS_RSRC2, PS_USER_DATA)] {
        for mask in 0..4 {
            let mut regs = Regs::unwritten();
            for half in 0..2 {
                if mask & (1 << half) != 0 { regs.set(Space::Sh, lo + half, half + 1); }
            }
            guard(&mut batch, at, PROGRAM_HALVES, Field::ProgramHalves { regs: &regs, lo }, mask == 3);
        }
        for encoded in 0..64 {
            let mut regs = Regs::unwritten();
            guard(&mut batch, at, USER_COUNT, Field::UserCount { regs: &regs, rsrc }, false);
            regs.set(Space::Sh, rsrc, encoded << 1);
            guard(&mut batch, at, USER_COUNT, Field::UserCount { regs: &regs, rsrc }, true);
            let count = user_count(sh(&regs, rsrc));
            guard(&mut batch, at, USER_BLOCK, Field::UserBlock { regs: &regs, base: user, count }, count == 0);
            for slot in 0..count {
                let reg = user + u32::from(slot);
                guard(&mut batch, at, USER_WORD, Field::UserWord { regs: &regs, reg }, false);
                regs.set(Space::Sh, reg, u32::from(slot));
                guard(&mut batch, at, USER_WORD, Field::UserWord { regs: &regs, reg }, true);
                guard(&mut batch, at, USER_BLOCK, Field::UserBlock { regs: &regs, base: user, count }, slot + 1 == count);
            }
        }
    }

    fn census<C: Census>(batch: &mut WitnessBatch, at: At) {
        let stages = NativeStages::<C>::with_objects(false, DeviceFacts::default(),
            Arc::new(AgcRegistry), Arc::new(MappedObjects::default()));
        let regs = iface_baseline().proven_for_test();
        let modes = crate::gpu::offer_modes::current();
        let result = stages.pixel_spec_observed::<false, true>(&regs, modes, |_, _, _| {}, || {
            let decision = trial(batch, Run::Fixture, at, CENSUS, census_class::<C>(), CENSUS_INPUT,
                adopt_census::<false, C, _>);
            assert!(!decision);
            decision
        });
        assert_eq!(result.unwrap(), stages.pixel_spec_impl::<false>(&regs, modes).unwrap());
    }
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    census::<super::super::images::NoDiag>(&mut batch, at);
    census::<super::super::issue::allwhy::ReplayCensus>(&mut batch, at);

    let spec = common_spec_of(&DeviceFacts::default(), StageKind::Fragment);
    // RDNA2 SOPP S_ENDPGM and S_ENDPGM_ORDERED_PS_DONE. The ordered
    // form requires the POPS declaration before the original plan error.
    for (word, named) in [(END_PGM, false), (0xbf9e_0000, true)] {
        let insts = decode_program(&[word]).unwrap();
        let original = || failed("plan_errors");
        let result = trial(&mut batch, Run::Fixture, at, POPS, "declared_shader", POPS_INPUT,
            |eval| preserve_pops(eval, &insts, &spec, original()));
        assert_eq!(result.detail != original().detail, named);
        assert_eq!(result.detail, preserve_pops(&mut Evaluation::off(), &insts, &spec, original()).detail);
    }
    stage_resource_and_translation_fixtures(&mut batch, at);
    batch
}

#[cfg(test)]
fn stage_resource_and_translation_fixtures(batch: &mut WitnessBatch, at: At) {
    use super::*;
    use crate::gpu::offer::{Offer, Report};
    use super::super::{issue::{arena::RangeSet, allwhy::what_if::wifrange::witnesses}, images::NoDiag};

    let stages = NativeStages::<NoDiag>::with_device(false, DeviceFacts::default());
    let arena = witnesses::Memory::new();
    let guest = Guest { arena: &arena, stale: &RangeSet::default(), unrun: None,
        blanket: false, log: None, sub: None, lax: None, watch: () };
    // AMD RDNA2 Table 99 BUFFER_STORE_DWORD, and V# Table 37 TYPE.
    let words = [0xe070_0000, 0x8000_0000, END_PGM];
    let code = NativeStages::<NoDiag>::decode_words(words.to_vec(), content_hash(&words)).unwrap();
    let plan = NativeStages::<NoDiag>::make_plan(&code, 4, 0).unwrap();
    for typ in 0..4 {
        let user = [0x8000, 4 << 16, 8, (typ << 30) | (2 << 28)];
        let result = trial(batch, Run::Fixture, at, RESOURCES, "bound_descriptors", RESOURCE_INPUT,
            |eval| adopt_resources(eval, &stages, &guest, &plan, &user, 0, &mut (), &mut Vec::new(), |_, _| (None, true)).0);
        // (A V# with TYPE other than 0 is bound undecided and refused by the lane that runs an access through it, covdesc2v2 COVDESC-0045: the
        // decode of this stage, which can name a lane, accepts it.)
        assert!(result.is_ok(), "{typ}: {:?}", result.err());
    }
    // (The refused edge of the row: a descriptor missing its fourth word is refused by the decode whatever its fields say.)
    let short = [0x8000, 4 << 16, 8];
    let result = trial(batch, Run::Fixture, at, RESOURCES, "bound_descriptors", RESOURCE_INPUT,
        |eval| adopt_resources(eval, &stages, &guest, &plan, &short, 0, &mut (), &mut Vec::new(), |_, _| (None, true)).0);
    assert!(result.is_err());
    let before = batch.events().count();
    // (A descriptor missing its fourth word is refused by the decode whatever its fields say.)
    let refused_user = [0x8000, 4 << 16, 8];
    let accepted_user = [0x8000, 4 << 16, 8, 2 << 28];
    let (selected, replaced) = trial(batch, Run::Fixture, at, RESOURCES, "bound_descriptors", RESOURCE_INPUT,
        |eval| adopt_resources(eval, &stages, &guest, &plan, &refused_user, 0, &mut (), &mut Vec::new(),
            |exact, stood| {
                assert!(exact.is_err());
                (Some(stages.resolve(&guest, &plan, &accepted_user, 0, &mut (), stood, None, None)), false)
            }));
    assert!(replaced && selected.is_ok());
    assert_eq!(batch.events().count(), before, "superseded descriptor result earned a receipt");

    let modes = crate::gpu::offer_modes::current();
    let offer = Offer { report: Report::everything() };
    let mut without_stores = offer.clone();
    without_stores.report.features.fragment_stores_and_atomics = false;
    let spec = Spec {
        user_sgprs: 4, resources: vec![ResSpec::Buffer { format: 0, dst_sel: 0xfac }],
        ..common_spec_of(&DeviceFacts::default(), StageKind::Fragment)
    };
    let base = super::lowering_seal::Inputs { modes, code: &code.insts, plan: &plan.plan, spec: &spec };
    for (physical, refused) in [(&offer, false), (&without_stores, true)] {
        let result = trial(batch, Run::Fixture, at, POST, "native_stage_translation", POST_INPUT,
            |eval| adopt_post(eval, base, None::<fn(_)>, || (Some(&offer), Some(physical))));
        if refused {
            assert!(matches!(result, Err(PostRefusal::Offer { reason, .. }) if reason.detail == "stage_stores_not_offered"));
        } else {
            assert!(result.is_ok());
        }
    }
    let pops = rdna::decode_native_program(&[0xbf9e_0000]).unwrap();
    let pops_plan = rdna::analysis::analyze_native(&pops, 0, 0, &Default::default());
    let pops_spec = common_spec_of(&DeviceFacts::default(), StageKind::Fragment);
    let refused = super::lowering_seal::Inputs { modes, code: &pops, plan: &pops_plan, spec: &pops_spec };
    let result = trial(batch, Run::Fixture, at, POST, "native_stage_translation", POST_INPUT,
        |eval| adopt_post(eval, refused, None::<fn(_)>, || panic!("a lowering refusal must precede offer access")));
    assert!(matches!(result, Err(PostRefusal::Lowering(_))));
}

#[cfg(test)]
#[test]
fn stage_writer_view_retains_the_observed_prefix_across_later_writes() {
    use super::super::issue::{allwhy::{AttributedBytes, ByteWriter, Frame}, seam::Unrun};
    let frame = Frame::new(3);
    let mut log = vec![(0x1000, 0x1004, 7, false), (0x1001, 0x1002, Unrun::NO_CMD, false)];
    frame.update_writes(&log);
    let held = frame.stage_writer_view();
    log.push((0x1001, 0x1005, 8, false));
    frame.update_writes(&log);
    assert_eq!(held.attribution(0x1001..0x1005), [
        AttributedBytes { bytes: 0x1001..0x1002, writer: ByteWriter::Unrecorded },
        AttributedBytes { bytes: 0x1002..0x1004, writer: ByteWriter::Recorded { position: 0, cmd: 7, image: false } },
        AttributedBytes { bytes: 0x1004..0x1005, writer: ByteWriter::Unrecorded },
    ]);
}
