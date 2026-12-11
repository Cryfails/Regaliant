//! The replay's report of every reason a refused dispatch fails for on its own (`holes-<i>.txt`, `also:`). Report only: it
//! reads what `SeamCompute::run` decides with, each check by itself and not behind the first refusal, and records and
//! changes nothing. A check that needs an input a failed one left unknown is not run: the input is named
//! `unknown:<input>`. Reasons that depend on a command that did not run (or ran on unproven data) are cascade ones (`*`).

use super::*;
use crate::gpu::native_frame::issue::seam::{Reason, Reasons};

impl<C: allwhy::Census, P: PicturePolicy, W: allwhy::what_if::Policy> SeamCompute<C, P, W> {
    pub(in crate::gpu::native_frame) fn binding_ranges_for_dispatch(&mut self, at: &At, d: &DispatchPacket, program: u64, regs: &Regs, cx: &mut Ctx<'_>, capture: &super::super::issue::allwhy::what_if::wifrange::Capture<'_>) {
        capture.under_predicate("compute/survey.rs::binding_ranges_for_dispatch", || {
            self.binding_ranges_for_dispatch_checked(at, d, program, regs, cx, capture);
        });
    }

    fn binding_ranges_for_dispatch_checked(&mut self, at: &At, d: &DispatchPacket, program: u64, regs: &Regs, cx: &mut Ctx<'_>, capture: &super::super::issue::allwhy::what_if::wifrange::Capture<'_>) {
        capture.stage("compute");
        if shader_en_clear_noop(d.initiator) {
            capture.record(R::ResourcePlan, 0, RangeOutcome::NotApplicable("dispatch_shader_disabled"), None, None);
            return;
        }
        let rsrc2 = regs.get(Space::Sh, REG_RSRC2);
        let user_sgprs = (rsrc2 >> 1) & 0x1f;
        if !regs.proven(Space::Sh, REG_RSRC2) || user_sgprs > MAX_USER_SGPRS {
            capture.record(R::ResourcePlan, 0, RangeOutcome::Exact(false), None, Some("dispatch_user_sgpr_count_unproved_or_invalid"));
            return;
        }
        if !regs.proven(Space::Sh, REG_PGM_LO) || !regs.proven(Space::Sh, REG_PGM_LO + 1) {
            capture.record(R::ResourcePlan, 0, RangeOutcome::Exact(false), None, Some("dispatch_program_address_unproved"));
            return;
        }
        let locals_proved = (0..3).all(|i| regs.proven(Space::Sh, REG_NUM_THREAD_X + i));
        let forced_start = d.initiator & INITIATOR_FORCE_START_AT_000 != 0;
        let start_proved = forced_start || (0..3).all(|i| regs.proven(Space::Sh, REG_START_X + i));
        let launch = if !d.predicated && locals_proved && start_proved {
            d.groups.and_then(|groups| {
                let local = [0, 1, 2].map(|i| regs.get(Space::Sh, REG_NUM_THREAD_X + i) & 0xffff);
                let start = if forced_start { [0; 3] } else { [0, 1, 2].map(|i| regs.get(Space::Sh, REG_START_X + i)) };
                direct_launch(groups, start, d.initiator, local, self.gpu.max_group_count()).ok()
            })
        } else { None };
        if launch.as_ref().is_some_and(|launch| launch.past_end || launch.count.contains(&0)) {
            capture.record(R::ResourcePlan, 0, RangeOutcome::NotApplicable("dispatch_direct_zero_work"), None, None);
            return;
        }
        if launch.is_none() {
            capture.set_context("dispatch_launch_reaches_resource_binding");
        }
        if !locals_proved {
            capture.record(R::ResourcePlan, 0, RangeOutcome::Exact(false), None, Some("dispatch_launch_seed_registers_unproved"));
            return;
        }
        let code_base = program_address(regs);
        let plan = match capture.seal_range("compute/survey.rs::binding_ranges_for_dispatch", "binding.plan",
            "the captured launch, user SGPR layout and selected program", |context| {
                let seeds = super::tid_seeds(regs);
                if let Some((batch, input)) = context {
                    let mut evaluation = rdna::seal::Evaluation::<rdna::seal::On>::begin(batch, || input);
                    self.observed_plan_evaluated(cx.io.arena, program, code_base, rsrc2, seeds, &mut evaluation)
                } else {
                    self.observed_plan(cx.io.arena, program, code_base, rsrc2, seeds)
                }
            }) {
            Ok(plan) => plan,
            Err(why) => {
                decisive_table_visit(capture, R::ResourcePlan, 0, "dispatch_program_plan_resolves", false, why.addr);
                capture.record(R::ResourcePlan, 0, RangeOutcome::Exact(false), why.addr, Some(why.verdict));
                return;
            }
        };
        capture.exact(R::ResourcePlan, true, None);
        decisive_table_visit(capture, R::ResourcePlan, 0, "dispatch_program_plan_resolves", true, None);
        capture.set_user_proof(user_sgprs, |i| regs.proven(Space::Sh, REG_USER_DATA + i));
        let wave64 = d.initiator & INITIATOR_W32 == 0;
        let id = NonZeroU64::new(program).map(|cs| ComputeId { cs, spec: ComputeSpec { wave64 } });
        let stored = id.as_ref().and_then(|id| lookup::<true>(cx, id, ComputeLookup::Id).ok());
        let slots = id.as_ref().and_then(|id| self.slots.slots(id).ok());
        self.survey_range_resources::<true>(at, regs, cx, &plan.plan, &plan.image_uses, &plan.fetches, slots.as_ref(), &plan.fmt, user_sgprs, code_base,
            stored.as_ref().map(|p| p.object.addresses), wave64, &mut Vec::new(), Some(&mut allwhy::Evidence::default()), capture);
    }

    fn observe_texel_binding(
        &self, index: usize, v: &Vsharp, placed: Placed,
        fmt: &Result<rdna::translate::fmtplan::FormatPlan, &'static str>, slots: Option<&ComputeSlots>,
        addressed: Option<bool>, watch: impl Watch,
    ) {
        let support = |format, feature| super::super::bindless::what_if_texel_support(format, feature).expect("device offer loaded");
        let support: &dyn Fn(vk::Format, vk::FormatFeatureFlags) -> bool = &support;
        let offer = crate::gpu::vk::try_ctx().map(|_| support);
        self.observe_texel_binding_with_offer(index, v, placed, fmt, slots, addressed, offer, watch);
    }

    pub(in crate::gpu::native_frame) fn observe_texel_binding_with_offer(
        &self, index: usize, v: &Vsharp, placed: Placed,
        fmt: &Result<rdna::translate::fmtplan::FormatPlan, &'static str>, slots: Option<&ComputeSlots>,
        addressed: Option<bool>, support: Option<&dyn Fn(vk::Format, vk::FormatFeatureFlags) -> bool>, watch: impl Watch,
    ) {
        use rdna::translate::fmtplan::Form;
        use super::super::{bindless, fmtbuf};
        let fmt = match fmt {
            Ok(fmt) => fmt,
            Err(reason) => {
                watch.unknown(R::TexelRoute, reason);
                return;
            }
        };
        if !fmt.has_form(index, Form::Texel) {
            watch.record(R::TexelRoute, 0, RangeOutcome::NotApplicable("formatted_buffer_has_no_texel_form"), None, None);
            return;
        }
        let Some((class, storage)) = fmt.texel_of(index) else {
            watch.unknown(R::TexelRoute, "formatted_buffer_texel_spec_unproved");
            return;
        };
        let Some(support) = support else {
            watch.unknown(R::TexelOffer, "texel_buffer_device_offer_unobserved");
            return;
        };
        let mine = fmt.texels.iter().filter(|t| t.res == index).collect::<Vec<_>>();
        let limit = self.gpu.fmt_limits();
        let offset = placed.buf.map_or(0, |buf| buf.offset);
        let result = fmtbuf::texel_view_with_watch(&limit, support, v, &mine, class, storage,
            v.stride, placed.range.len, offset, watch);
        watch.under_predicate("compute/survey.rs::observe_texel_binding", || match result {
            Ok((fmtbuf::TexelBind::View { format, range }, class, info)) => {
                let binding = slots.and_then(|slots| slots.res.iter().filter(|slot| slot.res as usize == index)
                    .map(|slot| slot.binding).find(|&binding| bindless::array_dim_class(binding).is_some_and(|(_, k)| k == class.code())));
                watch.route(R::TexelRoute, true, "texel_view");
                decisive_table_visit(watch, R::TexelRoute, 0, "formatted_buffer_binding_route_available", true, None);
                let table = bindless::existing();
                bindless::observe_texel_registration_in(binding, storage, range, info.back, placed.buf, format, table.as_deref(), watch);
            }
            Ok((fmtbuf::TexelBind::Raw { view_refusal, .. }, _, _)) => match addressed {
                Some(addressed) => {
                    watch.record(R::TexelRoute, 1, RangeOutcome::Exact(addressed), None, Some(view_refusal));
                    decisive_table_visit(watch, R::TexelRoute, 0, "formatted_buffer_binding_route_available", addressed, None);
                }
                None => watch.unknown(R::TexelRoute, "texel_store_addressing_unproved"),
            },
            Err(reason) => watch.record(R::TexelRoute, 1, RangeOutcome::Exact(false), None, Some(reason)),
        });
    }

    /// Every reason the dispatch fails for on its own; `why`: the refusal the walk named.
    pub(super) fn survey(&mut self, at: &At, d: &DispatchPacket, program: u64, regs: &Regs, cx: &mut Ctx<'_>, why: &Why) -> Reasons {
        let mut found: Vec<Reason> = Vec::new();
        self.survey_into::<false, false>(at, d, program, regs, cx, &mut found, None, &mut ShadowTrace::new(None, *at));
        self.lax.borrow_mut().clear();
        Reasons::of(&why.hole, found)
    }

    pub(in crate::gpu::native_frame) fn observe<const WHAT_IF: bool>(&mut self, at: &At, d: &DispatchPacket, program: u64, regs: &Regs, cx: &mut Ctx<'_>, evidence: &mut allwhy::Evidence, trace: &mut ShadowTrace<'_, WHAT_IF>) {
        if shader_en_clear_noop(d.initiator) {
            return;
        }
        let mut reasons = Vec::new();
        self.survey_into::<true, WHAT_IF>(at, d, program, regs, cx, &mut reasons, Some(evidence), trace);
        for reason in reasons {
            evidence.reason(reason);
        }
    }

    fn survey_into<const OBSERVE: bool, const WHAT_IF: bool>(&mut self, at: &At, d: &DispatchPacket, program: u64, regs: &Regs, cx: &mut Ctx<'_>, out: &mut Vec<Reason>, mut evidence: Option<&mut allwhy::Evidence>, trace: &mut ShadowTrace<'_, WHAT_IF>) {
        let hole_of = |w: &Why| Reason::own(w.hole.clone());
        let replay = cx.unrun.is_replay();
        let run_all = !OBSERVE && cx.unrun.run_all();
        if d.predicated {
            out.push(Reason::own(refusal::PREDICATION_UNPROVEN));
        }
        if WHAT_IF {
            trace.sgpr_window(self.gpu.sgpr_offer());
        }
        let cs = NonZeroU64::new(program);
        let Some(cs) = cs else {
            trace.native_result(ShadowCheck::StoreId, 0, 0, &Err::<(), _>(refusal::PGM_EMPTY));
            trace.note(ShadowCheck::StorePlan, ShadowOutcome::Unresolved("program_unidentified"));
            out.push(Reason::own(refusal::PGM_EMPTY));
            out.push(Reason::unknown("store_program"));
            return;
        };
        let id = ComputeId { cs, spec: ComputeSpec { wave64: d.initiator & INITIATOR_W32 == 0 } };
        let user_sgprs = user_sgpr_count(regs.get(Space::Sh, REG_RSRC2));
        let code_base = program_address(regs);

        // The store's answer.
        let mut specs: Option<(Vec<Option<ResSpec>>, bool)> = None;
        // `--run-all`: the lax store's program stands in for a strict miss, as `run` takes it (its slots are used below).
        let mut lax_slots: Option<ComputeSlots> = None;
        let mut by_header: Option<DispatchHeader> = None;
        let by_id = lookup::<OBSERVE>(cx, &id, ComputeLookup::Id);
        trace.native_result(ShadowCheck::StoreId, 0, 0, &by_id);
        let prog = match by_id {
            Ok(p) => Some(p),
            // One id under several stored headers: the dispatch's own RSRC2 and thread counts choose, as `run` does.
            Err(refusal::STORE_HEADER_AMBIGUOUS) => {
                let raw_header = DispatchHeader::read(regs);
                let thread_proved = WHAT_IF && (0..3).all(|axis| regs.proven_addr(sh_address(REG_NUM_THREAD_X + axis)));
                if WHAT_IF {
                    if thread_proved {
                        trace.native_result(ShadowCheck::StoreHeaderDecode, 0, 0, &raw_header);
                    } else {
                        for axis in 0..3 {
                            let index = REG_NUM_THREAD_X + axis;
                            let outcome = if regs.proven_addr(sh_address(index)) {
                                ShadowOutcome::Exact(partial_count_clear(regs.get(Space::Sh, index)))
                            } else {
                                ShadowOutcome::MaskEqual { mask: 0xffff_0000, expected: 0 }
                            };
                            trace.native(ShadowCheck::StoreHeaderDecode, 0, axis as u8, outcome, Some(refusal::PARTIAL_GROUP));
                        }
                    }
                }
                let header_proved = thread_proved && regs.proven_addr(sh_address(REG_RSRC2));
                match raw_header {
                    Ok(header) => {
                        let result = lookup::<OBSERVE>(cx, &id, ComputeLookup::Header(&header));
                        if header_proved {
                            trace.native_result(ShadowCheck::StoreHeader, 0, 0, &result);
                        } else {
                            trace.note(ShadowCheck::StoreHeader, ShadowOutcome::Unresolved("header_register_unproved"));
                        }
                        match result {
                        Ok(p) => {
                            by_header = Some(header);
                            Some(p)
                        }
                        Err(n) => match run_all.then(|| cx.shaders.lax_compute(&id, None)).flatten() {
                            Some(l) => {
                                lax_slots = Some(l.slots);
                                Some(l.program)
                            }
                            None => {
                                out.push(Reason::own(if n == refusal::STORE_MISS { cx.shaders.compute_refusal(at.packet).unwrap_or(n) } else { n }));
                                None
                            }
                        },
                        }
                    }
                    Err(n) => {
                        trace.note(ShadowCheck::StoreHeader, ShadowOutcome::Unresolved("header_decode_refused"));
                        out.push(Reason::own(n));
                        None
                    }
                }
            }
            Err(refusal::STORE_SPEC_AMBIGUOUS) => {
                let result = if OBSERVE {
                    self.observed_plan(cx.io.arena, program, code_base, regs.get(Space::Sh, REG_RSRC2), super::tid_seeds(regs))
                        .and_then(|a| self.dispatch_specs_of::<true>(cx.io.arena, cx.unrun.book(), at, regs, &a, false))
                } else {
                    self.dispatch_specs(cx.io.arena, cx.unrun.book(), at, regs, program)
                };
                trace.native_result(ShadowCheck::StoreSpecs, 0, 0, &result.as_ref().map_err(|why| why.verdict));
                match result {
                    Ok((s, addresses)) => {
                        let r = lookup::<OBSERVE>(cx, &id, ComputeLookup::Specs(&s[..], addresses));
                        trace.native_result(ShadowCheck::StoreSpecLookup, 0, 0, &r);
                        let lax = if r.is_err() && run_all { cx.shaders.lax_compute(&id, Some(&s[..])) } else { None };
                        specs = Some((s, addresses));
                        match (r, lax) {
                            (Ok(p), _) => Some(p),
                            (Err(_), Some(l)) => {
                                lax_slots = Some(l.slots);
                                Some(l.program)
                            }
                            (Err(n), None) => {
                                out.push(Reason::own(if n == refusal::STORE_MISS { cx.shaders.compute_refusal(at.packet).unwrap_or(n) } else { n }));
                                None
                            }
                        }
                    }
                    Err(w) => {
                        out.push(hole_of(&w));
                        out.push(Reason::unknown("dispatch_specs"));
                        trace.note(ShadowCheck::StoreSpecLookup, ShadowOutcome::Unresolved("dispatch_specs_unproved"));
                        None
                    }
                }
            }
            Err(n) => match run_all.then(|| cx.shaders.lax_compute(&id, None)).flatten() {
                Some(l) => {
                    lax_slots = Some(l.slots);
                    Some(l.program)
                }
                None => {
                    out.push(Reason::own(if n == refusal::STORE_MISS { cx.shaders.compute_refusal(at.packet).unwrap_or(n) } else { n }));
                    None
                }
            },
        };
        if OBSERVE {
            observe_register_fields(regs, prog.as_ref(), d.initiator, out);
            if let Some(scope) = trace.scope() {
                what_if_register_fields(scope, *at, regs, prog.as_ref(), d.initiator);
            }
        }
        // The packet's own words.
        let unknown_bits = d.initiator & !INITIATOR_KNOWN;
        if unknown_bits != 0 {
            out.push(Reason::own(refusal::INITIATOR_BITS_UNKNOWN));
        }
        let mut local = [0u32; 3];
        for (k, l) in local.iter_mut().enumerate() {
            let w = regs.get(Space::Sh, REG_NUM_THREAD_X + k as u32);
            if w >> 16 != 0 {
                out.push(Reason::own(refusal::PARTIAL_GROUP));
            }
            *l = w & 0xFFFF;
        }
        if partial_tg_en_without_counts(d.initiator, regs) {
            out.push(Reason::own(refusal::PARTIAL_TG_EN_WITHOUT_COUNTS));
        }
        match &prog {
            Some(p) => {
                if let Some(scope) = trace.scope() {
                    for (part, (index, mask, want)) in [
                        (REG_RSRC2, u32::MAX, p.rsrc2),
                        (REG_NUM_THREAD_X, 0xffff, p.object.local_size[0]),
                        (REG_NUM_THREAD_X + 1, 0xffff, p.object.local_size[1]),
                        (REG_NUM_THREAD_X + 2, 0xffff, p.object.local_size[2]),
                    ].into_iter().enumerate() {
                        let have = regs.proven_addr(sh_address(index)).then(|| regs.get(Space::Sh, index) & mask);
                        let outcome = if want & !mask != 0 {
                            ShadowOutcome::Exact(false)
                        } else {
                            have.map_or(ShadowOutcome::MaskEqual { mask, expected: want }, |value| ShadowOutcome::Exact(value == want))
                        };
                        scope.native(*at, ShadowCheck::StoreHeaderMatch.rule(), part as u8, outcome, have.map(u64::from), Some(refusal::REGS_DIFFER_HEADER));
                    }
                }
                if local != p.object.local_size || regs.get(Space::Sh, REG_RSRC2) != p.rsrc2 {
                    out.push(Reason::own(refusal::REGS_DIFFER_HEADER));
                }
            }
            None => {
                trace.note(ShadowCheck::StoreHeaderMatch, ShadowOutcome::Unresolved("store_header_unavailable"));
                out.push(Reason::unknown("store_program"));
            }
        }
        if user_sgprs > MAX_USER_SGPRS {
            out.push(Reason::own(refusal::USER_SGPR_OVER_16));
        }

        // The launch.
        let start = if d.initiator & INITIATOR_FORCE_START_AT_000 != 0 { [0; 3] } else { [regs.get(Space::Sh, REG_START_X), regs.get(Space::Sh, REG_START_X + 1), regs.get(Space::Sh, REG_START_X + 2)] };
        let mut proof_launch = None;
        match (d.groups, d.indirect) {
            (Some(g), None) => {
                match direct_launch(g, start, d.initiator, local, self.gpu.max_group_count()) {
                    Err(n) => {
                        out.push(Reason::own(n));
                        if OBSERVE && n == refusal::DISPATCH_START_NOT_GROUP_ALIGNED {
                            out.push(Reason::unknown("dispatch_base_limit:group_alignment"));
                        }
                    }
                    Ok(launch) if OBSERVE && (launch.past_end || launch.count.contains(&0)) => return,
                    Ok(launch) if WHAT_IF => proof_launch = Some(launch),
                    Ok(_) => {}
                }
            }
            (None, Some(r)) => {
                if let Err(n) = cx.io.arena.locate(r) {
                    out.push(Reason::own(n));
                }
                if replay && cx.unrun.covers(r) {
                    out.push(Reason::with(refusal::INDIRECT_ARGS_UNRUN_WRITER, true, if OBSERVE { evidence.as_deref().expect("run-all evidence").overlapping_writers(r, true) } else { cx.unrun.roots_or_unknown(r) }));
                    out.push(Reason::unknown("indirect_args_words"));
                }
                if OBSERVE {
                    cx.images.observe_guest_sync_range(cx.io.arena, r, evidence.as_deref_mut().expect("run-all evidence"));
                    if let Some(kind) = cx.io.arena.save_hole(r) {
                        if super::super::guest::rewrote_pages(cx.io.arena, &self.written, cx.io.arena.submission(at.queue, at.submit), r).is_none() {
                            out.push(Reason::own(super::super::draw::save_kind_name(kind)));
                        }
                    }
                }
                if start != [0; 3] {
                    out.push(Reason::own(refusal::INDIRECT_DISPATCH_START_OFFSET));
                }
            }
            _ => out.push(Reason::own(refusal::PACKET_SHORT)),
        }

        // The program's plan.
        if user_sgprs > MAX_USER_SGPRS {
            out.push(Reason::unknown("plan"));
            trace.note(ShadowCheck::StorePlan, ShadowOutcome::Unresolved("user_sgpr_count_refused"));
            return;
        }
        let rsrc2 = regs.get(Space::Sh, REG_RSRC2);
        let seeds = super::tid_seeds(regs);
        let analysis = if OBSERVE { self.observed_plan(cx.io.arena, program, code_base, rsrc2, seeds) } else { self.plan(cx.io.arena, program, code_base, rsrc2, seeds) };
        if WHAT_IF {
            if regs.proven_addr(sh_address(REG_RSRC2)) && ptr_registers_proved(&rdna::analysis::Ptr::Pc(0), regs) {
                let result = analysis.as_ref().map_err(|why| why.verdict);
                if prog.is_none() {
                    trace.assuming("store_accepts_same_program", |trace| {
                        trace.native_result(ShadowCheck::StorePlan, 0, 0, &result);
                    });
                } else {
                    trace.native_result(ShadowCheck::StorePlan, 0, 0, &result);
                }
            } else {
                trace.note(ShadowCheck::StorePlan, ShadowOutcome::Unresolved("program_or_launch_registers_unproved"));
            }
        }
        let proof_operands_known = WHAT_IF && regs.proven_addr(sh_address(REG_RSRC2))
            && ptr_registers_proved(&rdna::analysis::Ptr::Pc(0), regs);
        if WHAT_IF {
            if proof_operands_known {
                trace.program_shapes(program, code_base, user_sgprs as u16, || Self::decode_program(cx.io.arena, program, code_base));
            } else {
                trace.note(ShadowCheck::CopyShape, ShadowOutcome::Unresolved("program_or_launch_registers_unproved"));
                trace.note(ShadowCheck::FillShape, ShadowOutcome::Unresolved("program_or_launch_registers_unproved"));
            }
        }
        let analysed = match analysis {
            Ok(a) => a,
            Err(w) => {
                out.push(hole_of(&w));
                out.push(Reason::unknown("plan"));
                return;
            }
        };
        if WHAT_IF && proof_operands_known {
            self.observe_copy_and_fill(at, d, regs, cx, &analysed, proof_launch, trace);
        }
        let plan = &analysed.plan;
        for (rule, applies, na, name) in [
            (ShadowCheck::GfxOrder, at.queue == crate::gpu::GFX, "compute_queue", refusal::GFX_DISPATCH_ORDER_UNPROVEN),
            (ShadowCheck::AppendOrder, d.initiator & INITIATOR_ORDERED_APPEND != 0, "ordered_append_clear", refusal::ORDERED_APPEND_WITH_ORDERED_COUNT),
        ] {
            if let Some(scope) = trace.scope() {
                let outcome = if applies { ShadowOutcome::Exact(analysed.order != WaveOrder::Refused) } else { ShadowOutcome::NotApplicable(na) };
                scope.native(*at, rule.rule(), 0, outcome, None, Some(name));
            }
        }
        if at.queue == crate::gpu::GFX && analysed.order == WaveOrder::Refused {
            out.push(Reason::own(refusal::GFX_DISPATCH_ORDER_UNPROVEN));
        }
        if analysed.order == WaveOrder::Refused && d.initiator & INITIATOR_ORDERED_APPEND != 0 && (OBSERVE || at.queue != crate::gpu::GFX) {
            out.push(Reason::own(refusal::ORDERED_APPEND_WITH_ORDERED_COUNT));
        }
        let Some(prog) = prog else {
            trace.note(ShadowCheck::StoreSlots, ShadowOutcome::Unresolved("strict_store_program_unavailable"));
            trace.note(ShadowCheck::BindingCount, ShadowOutcome::Unresolved("strict_store_program_unavailable"));
            out.push(Reason::unknown("store_slots"));
            let mut visit = |trace: &mut ShadowTrace<'_, WHAT_IF>| {
                self.survey_resources::<OBSERVE, WHAT_IF>(at, regs, cx, plan, &analysed.image_uses, &analysed.fetches,
                    None, user_sgprs, code_base, false, d.initiator & super::INITIATOR_W32 == 0, out, evidence.as_deref_mut(), trace);
            };
            if WHAT_IF {
                // The existing survey observes only the non-addressed binding
                // route without a stored form. Its range decisions are conditional.
                trace.assuming("store_accepts_same_program_with_descriptor_bindings", visit);
            } else {
                visit(trace);
            }
            return;
        };
        let same = plan.resources.len() == prog.bindings.len()
            && plan.resources.iter().zip(&prog.bindings).enumerate().all(|(i, (r, b))| {
                let kind = match r.kind {
                    ResKind::Buffer | ResKind::Global => BindKind::Buffer,
                    ResKind::Image => BindKind::Image,
                    ResKind::Sampler => BindKind::Sampler,
                    ResKind::ImageTable => BindKind::ImageTable,
                };
                b.res as usize == i && b.kind == kind && b.writes == r.written
            });
        if let Some(scope) = trace.scope() {
            scope.native(*at, ShadowCheck::BindingCount.rule(), 0, ShadowOutcome::Exact(plan.resources.len() == prog.bindings.len()),
                Some(plan.resources.len() as u64), Some(refusal::PLAN_DIFFERS_STORE));
        }
        let has_table = plan.resources.iter().any(|r| r.kind == ResKind::ImageTable);
        if !same {
            let name = if OBSERVE && has_table && !prog.object.bindless { refusal::IMAGE_TABLE } else { refusal::PLAN_DIFFERS_STORE };
            out.push(Reason::own(name));
        }
        if OBSERVE && has_table {
            if !prog.object.bindless {
                out.push(Reason::own(refusal::IMAGE_TABLE));
            } else if cx.ring == 0 {
                out.push(Reason::own(refusal::RING_UNAVAILABLE));
            }
        }
        let slots = match (&lax_slots, &specs) {
            (Some(l), _) => Ok(l.clone()),
            (None, Some((s, addresses))) => self.slots.slots_for(&id, &s[..], *addresses),
            (None, None) => match &by_header {
                Some(h) => self.slots.slots_by_header(&id, h),
                None => self.slots.slots(&id),
            },
        };
        trace.native_result(ShadowCheck::StoreSlots, 0, 0, &slots);
        let slots = match slots {
            Ok(s) => Some(s),
            Err(n) => {
                out.push(Reason::own(n));
                None
            }
        };
        let sgpr_block_fits = sgpr_block_fits(plan, prog.object.bindless, trace);
        if (!OBSERVE || !prog.object.bindless) && !sgpr_block_fits {
            out.push(Reason::own(refusal::SGPR_BLOCK_TOO_LARGE));
        }
        if let Some(s) = &slots {
            for r in &s.res {
                if let Some(n) = r.unsupported {
                    // The comparing form of a sampler a depth-comparing sample reads is bound (`compare::unsupported`).
                    if n == super::compare::SLOT && analysed.compare_pairs.iter().any(|&(_, smp)| smp == r.res as usize) {
                        continue;
                    }
                    out.push(Reason::own(n));
                }
            }
        } else {
            out.push(Reason::unknown("store_slots"));
        }
        self.survey_resources::<OBSERVE, WHAT_IF>(at, regs, cx, plan, &analysed.image_uses, &analysed.fetches, slots.as_ref(), user_sgprs, code_base, prog.object.addresses, d.initiator & super::INITIATOR_W32 == 0, out, evidence.as_deref_mut(), trace);
    }

    /// Reuse the same pure proof on the command-entry version. Recording or
    /// publishing hypothetical writes would change the answers for later reads.
    fn observe_copy_and_fill<const WHAT_IF: bool>(
        &self, at: &At, packet: &DispatchPacket, regs: &Regs, cx: &Ctx<'_>,
        analysed: &Analysed, launch: Option<DirectLaunch>, trace: &mut ShadowTrace<'_, WHAT_IF>,
    ) {
        let (start, local) = what_if_launch_regs(packet, regs);
        let [Some(lx), Some(ly), Some(lz)] = local else {
            trace.note(ShadowCheck::FillLaunch, ShadowOutcome::Unresolved("launch_local_size_unproved"));
            trace.note(ShadowCheck::CopyLaunch, ShadowOutcome::Unresolved("launch_local_size_unproved"));
            return;
        };
        if packet.indirect.is_some() {
            trace.note(ShadowCheck::FillLaunch, ShadowOutcome::NotApplicable("fill_requires_direct_launch"));
            trace.note(ShadowCheck::CopyLaunch, ShadowOutcome::NotApplicable("copy_requires_direct_launch"));
            return;
        }
        let Some(launch) = launch.filter(|_| !start.contains(&None)) else {
            trace.note(ShadowCheck::FillLaunch, ShadowOutcome::Unresolved("validated_direct_launch_unavailable"));
            trace.note(ShadowCheck::CopyLaunch, ShadowOutcome::Unresolved("validated_direct_launch_unavailable"));
            return;
        };
        let rsrc2 = regs.get(Space::Sh, REG_RSRC2);
        let user_sgprs = user_sgpr_count(rsrc2);
        let known: Vec<_> = (0..user_sgprs).map(|i| {
            let index = REG_USER_DATA + i;
            regs.proven_addr(sh_address(index)).then(|| regs.get(Space::Sh, index))
        }).collect();
        let user = known.iter().copied().collect::<Option<Vec<_>>>();
        let groups = launch.end;
        let local = [lx, ly, lz];
        let whole = launch.base == [0; 3] && launch.whole_threads;
        if let Ok(shape) = &analysed.fill {
            match &user {
                Some(user) => trace.fill_proof(shape, user, rsrc2, groups, local, whole),
                None => trace.partial_fill_proof(shape, &known, rsrc2, groups, local, whole),
            }
        } else {
            trace.note(ShadowCheck::FillLaunch, ShadowOutcome::Unresolved("fill_shape_unproved"));
        }
        if let Ok(shape) = &analysed.copy {
            let guest = Guest { arena: cx.io.arena, stale: &self.stale, unrun: cx.unrun.book(), blanket: true, log: None, sub: cx.io.arena.submission(at.queue, at.submit), lax: None, watch: () };
            let word = |address| guest.word(address).map_err(|why| why.verdict);
            trace.copy_proof(shape, &known, rsrc2, groups, local, whole, &word);
        } else {
            trace.note(ShadowCheck::CopyLaunch, ShadowOutcome::Unresolved("copy_shape_unproved"));
        }
    }

    /// The descriptors the program names and what each resolves to: words read as the walk reads them (the words a skipped
    /// command may have written, or the save does not prove, are the reasons), the V# and T# against the store's spec, the
    /// buffer's place, the image's and sampler's decode, and what the dispatch reads that nothing that ran proved.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::gpu::native_frame) fn survey_resources<const OBSERVE: bool, const WHAT_IF: bool>(
        &mut self, at: &At, regs: &Regs, cx: &mut Ctx<'_>, plan: &Plan, image_uses: &[crate::gpu::native_frame::issue::seam::ImageUses], fetches: &[Vec<crate::gpu::native_frame::images::Fetch>], slots: Option<&ComputeSlots>,
        user_sgprs: u32, code_base: u64, addressed: bool, wave64: bool, out: &mut Vec<Reason>, mut evidence: Option<&mut allwhy::Evidence>, trace: &mut ShadowTrace<'_, WHAT_IF>,
    ) {
        let replay = cx.unrun.is_replay();
        let run_all = cx.unrun.run_all();
        let user: Vec<u32> = (0..user_sgprs).map(|i| regs.get(Space::Sh, REG_USER_DATA + i)).collect();
        let guest = super::super::guest::GuestReader::<OBSERVE> { arena: cx.io.arena, stale: &self.stale, unrun: cx.unrun.book(), blanket: true, log: None, sub: cx.io.arena.submission(at.queue, at.submit), lax: None, watch: () };
        // Scalar loads: the words the SGPR block holds.
        for (index, (l, _)) in plan.loads.iter().zip(tr::load_offsets(plan)).enumerate() {
            let pointer = guest.ptr_addr(&l.ptr, &user, code_base);
            let check_pointer = trace.scope().is_some();
            let known = !check_pointer || ptr_registers_proved(&l.ptr, regs);
            if check_pointer {
                if known {
                    trace.native_result(ShadowCheck::ScalarPointer, index as u64, 0, &pointer.as_ref().map_err(|err| err.verdict));
                } else {
                    trace.indexed(ShadowCheck::ScalarPointer, index as u64, 0, ShadowOutcome::Unresolved("scalar_pointer_register_words_unproved"), None);
                }
            }
            match pointer {
                Ok(base) => {
                    for k in 0..l.dwords as u64 {
                        let word = guest.word(base + l.offset as u64 + 4 * k);
                        if check_pointer {
                            let instance = (index as u64) << 32 | k;
                            if known {
                                trace.native_result(ShadowCheck::ScalarWord, instance, 0, &word.as_ref().map_err(|err| err.verdict));
                            } else {
                                trace.indexed(ShadowCheck::ScalarWord, instance, 0, ShadowOutcome::Unresolved("scalar_pointer_register_words_unproved"), None);
                            }
                        }
                        if let Err(w) = word {
                            out.push(word_reason::<OBSERVE>(&w, cx, evidence.as_deref()));
                            if !OBSERVE { break; }
                        }
                    }
                }
                Err(w) => out.push(word_reason::<OBSERVE>(&w, cx, evidence.as_deref())),
            }
        }
        let recorded = super::super::ranges::RecordedBindings::new(plan);
        let mut backings = super::super::ranges::TableBackings::new(plan);
        let tables = plan.resources.iter().enumerate().filter(|(_, res)| res.kind == ResKind::ImageTable).map(|(i, _)| {
            let source = super::prove_table_source::<OBSERVE, ()>(&guest, plan, i, &recorded, &user, code_base);
            if let Ok(source) = &source {
                source.include_backing(&mut backings, plan, i);
            }
            source
        }).collect::<Vec<_>>();
        let mut tables = tables.into_iter();
        let mut any_unread = false;
        let mut unknown_writers_done = false;
        for (i, res) in plan.resources.iter().enumerate() {
            let slot = slots.and_then(|s| s.res.iter().find(|s| s.res as usize == i));
            let resource = i as u64;
            let slot_outcome = slots.map_or(ShadowOutcome::Unresolved("store_slots_unavailable"), |_| ShadowOutcome::Exact(slot.is_some()));
            trace.native(ShadowCheck::ResourceSlot, resource, 0, slot_outcome, Some(refusal::SLOT_MISSING));
            if OBSERVE && slots.is_some() && slot.is_none() {
                out.push(Reason::own(refusal::SLOT_MISSING));
            }
            let mut w = [0u32; 8];
            let mut readable = true;
            let backing = backings.bytes(i);
            trace.native_result(ShadowCheck::ResourceBacking, resource, 0, &backing);
            let table_bytes = match backing {
                Ok(bytes) => bytes,
                Err(name) => {
                    out.push(Reason::own(name));
                    continue;
                }
            };
            let mut unseen = 0u8;
            for (k, p) in res.dwords.iter().take(8).enumerate().filter(|_| !matches!(res.kind, ResKind::ImageTable | ResKind::Global)) {
                let word = guest.prov(p, &user, code_base);
                if trace.scope().is_some() {
                    let registers_known = prov_registers_proved(p, regs);
                    if !registers_known || word.is_err() {
                        unseen |= 1 << k;
                    }
                    if registers_known {
                        trace.native_result(ShadowCheck::DescriptorWord, resource, k as u8, &word.as_ref().map_err(|err| err.verdict));
                    } else {
                        trace.indexed(ShadowCheck::DescriptorWord, resource, k as u8, ShadowOutcome::Unresolved("descriptor_register_words_unproved"), None);
                    }
                }
                match word {
                    Ok(v) => w[k] = v,
                    Err(e) => {
                        out.push(word_reason::<OBSERVE>(&e, cx, evidence.as_deref()));
                        readable = false;
                        if !OBSERVE { break; }
                    }
                }
            }
            let mut descriptor_known = unseen == 0;
            if WHAT_IF && res.kind == ResKind::Buffer && !descriptor_known {
                if let Some(slot) = slot {
                    let matches = buffer_spec_of_form(res.formatted) == slot.spec;
                    trace.native(ShadowCheck::BufferSpec, resource, 0, ShadowOutcome::WifComp(ShadowDomain::BufferSpec(matches)), Some(refusal::SPEC_DIFFERS));
                }
                if only_buffer_records_unseen(unseen, res) {
                    let domain = buffer_record_domain(&Vsharp::decode(&w), res, addressed, wave64);
                    trace.native(ShadowCheck::BufferRange, resource, 0, ShadowOutcome::WifComp(domain), None);
                } else {
                    trace.native(ShadowCheck::BufferRange, resource, 0,
                        joint_buffer_range(&w, unseen, res, addressed, wave64), None);
                }
            }
            if WHAT_IF && !matches!(res.kind, ResKind::ImageTable | ResKind::Global) {
                let outcome = if readable && !descriptor_known {
                    ShadowOutcome::Unresolved("descriptor_register_words_unproved")
                } else {
                    ShadowOutcome::Exact(readable)
                };
                trace.native(ShadowCheck::DescriptorBind, resource, 0, outcome, None);
            }
            if !readable {
                any_unread = true;
                if OBSERVE {
                    out.push(Reason::unknown(&format!("descriptor_bind:{i}:words")));
                }
                continue;
            }
            match res.kind {
                ResKind::Buffer | ResKind::Global => {
                    let (base, size) = if res.kind == ResKind::Buffer {
                        let v = Vsharp::decode(&w);
                        if let Some(slot) = slot {
                            let same = buffer_spec(res.formatted, &v) == slot.spec;
                            if descriptor_known {
                                trace.native(ShadowCheck::BufferSpec, resource, 0, ShadowOutcome::Exact(same), Some(refusal::SPEC_DIFFERS));
                            }
                            if !same {
                                out.push(Reason::own(refusal::SPEC_DIFFERS));
                            }
                        }
                        let range = if WHAT_IF && descriptor_known {
                            super::buffer_range_with(&v, res, addressed, wave64, resource, trace)
                        } else {
                            super::buffer_range(&v, res, addressed, wave64)
                        };
                        match range {
                            Ok(size) => (if res.scalar { v.base & !3 } else { v.base }, size),
                            Err(name) => {
                                out.push(Reason::own(name));
                                continue;
                            }
                        }
                    } else {
                        let range = recorded.global_range(&guest, res, &user, code_base, table_bytes);
                        descriptor_known = trace.scope().is_none() || res.dwords.iter().all(|p| prov_registers_proved(p, regs));
                        if descriptor_known {
                            trace.native_result(ShadowCheck::BufferRange, resource, 0, &range.as_ref().map_err(|err| err.verdict));
                        } else {
                            trace.indexed(ShadowCheck::BufferRange, resource, 0, ShadowOutcome::Unresolved("global_range_register_words_unproved"), None);
                        }
                        match range {
                            Ok(range) => range,
                            Err(e) => {
                                out.push(word_reason::<OBSERVE>(&e, cx, evidence.as_deref()));
                                any_unread = true;
                                continue;
                            }
                        }
                    };
                    let length = super::super::ranges::require_bytes(size, res.kind);
                    if descriptor_known {
                        trace.native_result(ShadowCheck::BufferSize, resource, 0, &length);
                    } else {
                        trace.indexed(ShadowCheck::BufferSize, resource, 0, ShadowOutcome::Unresolved("range_unproved"), None);
                    }
                    let len = match length {
                        Ok(len) => len,
                        Err(name) => {
                            out.push(Reason::own(name));
                            continue;
                        }
                    };
                    let resource_range = super::GuestRange { base, len };
                    if WHAT_IF && !addressed && descriptor_known {
                        let offer = super::super::issue::allwhy::what_if::wifcomp::StorageReport {
                            max_range: self.gpu.max_range(),
                            alignment: self.gpu.storage_align(),
                            null_descriptor: self.gpu.null_storage(),
                        };
                        let offset = if len == 0 { None } else { cx.io.arena.locate(resource_range).ok().map(|buf| buf.offset) };
                        offer.observe(trace, resource, len, offset);
                    }
                    let placement = self.place_with::<WHAT_IF>(cx.io.arena, resource_range, !addressed,
                        (WHAT_IF && descriptor_known && res.kind == ResKind::Global).then_some((&mut *trace, resource)), (), ());
                    if descriptor_known {
                        trace.native_result(ShadowCheck::BufferPlace, resource, 0, &placement.as_ref().map_err(|err| err.verdict));
                    } else {
                        trace.indexed(ShadowCheck::BufferPlace, resource, 0, ShadowOutcome::Unresolved("range_unproved"), None);
                    }
                    match placement {
                        Err(e) => out.push(hole_name(&e)),
                        Ok(placed) => {
                            let reads = res.read && placed.range.len > 0;
                            let unrun_writer = replay && reads && cx.unrun.covers(placed.range);
                            let writer_outcome = if !descriptor_known {
                                ShadowOutcome::Unresolved("read_range_unproved")
                            } else if !reads {
                                ShadowOutcome::NotApplicable("no_buffer_read")
                            } else {
                                ShadowOutcome::Exact(!unrun_writer)
                            };
                            trace.native(ShadowCheck::BufferWriter, resource, 0, writer_outcome, Some(refusal::UNRUN_WRITER_READ));
                            if unrun_writer {
                                out.push(Reason::with(refusal::UNRUN_WRITER_READ, true, if OBSERVE { evidence.as_deref().expect("run-all evidence").overlapping_writers(placed.range, true) } else { cx.unrun.roots_or_unknown(placed.range) }));
                            }
                            // A read over an image's memory is served by a sync of the image's guest bytes into the arena
                            // (`ImageStore::sync_to_arena`): the reason is what that would refuse by, and the save's GPU-image holes it serves
                            // are no reason.
                            if OBSERVE && reads {
                                cx.images.observe_guest_sync_range(cx.io.arena, placed.range, evidence.as_deref_mut().expect("run-all evidence"));
                            }
                            let owed = !OBSERVE && reads && cx.images.guest_sync_owed(cx.io.arena, placed.range);
                            if owed {
                                if let Some(n) = cx.images.guest_sync_refusal(cx.io.arena, placed.range) {
                                    out.push(Reason::own(n));
                                }
                            }
                            if run_all && !res.written && placed.range.len > 0 {
                                let hole = cx.io.arena.save_hole(placed.range).filter(|k| !owed || !crate::gpu::native_frame::images::is_gpu_kind(k));
                                if let Some(kind) = hole {
                                    if !covered(&self.written, placed.range) {
                                        out.push(Reason::own(crate::gpu::native_frame::draw::save_kind_name(kind)));
                                    }
                                }
                            }
                        }
                    }
                }
                ResKind::Image => {
                    let uses = crate::gpu::native_frame::issue::seam::ImageUses { reach: super::dispatch_reach(fetches.get(i), plan, |p| guest.prov(p, &user, code_base).ok()), ..image_uses.get(i).copied().unwrap_or_default() };
                    survey_image::<OBSERVE>(cx, &w, res.written, res.read, uses, slot.map(|s| s.spec), out, evidence.as_deref_mut());
                    // A mip-selecting storage image: what its stores write must be proven (`mipproof.rs`).
                    if slot.is_some_and(|s| s.mips) {
                        let t = Tsharp::decode(&w);
                        let may_write = storage_mips_write_only(res);
                        trace.native(ShadowCheck::StorageMipRead, resource, 0, ShadowOutcome::Exact(may_write), Some("storage_mips_read"));
                        let span_fits = storage_mips_span_fits(&t);
                        trace.native(ShadowCheck::StorageMipSpan, resource, 0,
                            if descriptor_known { ShadowOutcome::Exact(span_fits) } else { ShadowOutcome::WifComp(ShadowDomain::StorageMipSpan) }, Some("storage_mips_views"));
                        // Keep the legacy secondary reasons based on the read flag.
                        if res.read {
                            out.push(Reason::own("storage_mips_read"));
                        }
                        if !span_fits {
                            out.push(Reason::own("storage_mips_views"));
                        }
                    }
                }
                ResKind::Sampler => {
                    let words = [w[0], w[1], w[2], w[3]];
                    if !OBSERVE {
                        if let Some(n) = cx.images.survey_sampler(&words, Default::default()) {
                            out.push(Reason::own(n));
                        }
                    } else if compare::reads_uses(words) {
                        out.push(Reason::unknown(&format!("sampler:{i}:view_use")));
                    } else if let Some(slots) = slots {
                        let rows = compare::sampler_rows(slots, i);
                        if rows.is_empty() && descriptor_known {
                            trace.native(ShadowCheck::SamplerBinding, resource, 0, ShadowOutcome::Exact(false), Some(refusal::SLOT_MISSING));
                        }
                        for (row_index, row) in rows.into_iter().enumerate() {
                            let refusal = cx.images.survey_sampler_compare(&words, row.compare, Default::default());
                            trace.native(ShadowCheck::SamplerBinding, resource << 32 | row_index as u64, 0,
                                if descriptor_known { ShadowOutcome::Exact(refusal.is_none()) } else { ShadowOutcome::Unresolved("sampler_words_unproved") }, refusal);
                            if let Some(n) = refusal {
                                out.push(Reason::own(n));
                            }
                        }
                    } else {
                        trace.native(ShadowCheck::SamplerBinding, resource, 0, ShadowOutcome::Unresolved("sampler_store_binding_unproved"), None);
                        out.push(Reason::unknown(&format!("sampler:{i}:store_binding")));
                    }
                }
                ResKind::ImageTable => {
                    let source = tables.next().expect("one result per table resource");
                    if OBSERVE {
                        observe_table_rows(&guest, cx, source, i, out, evidence.as_deref_mut().expect("run-all evidence"), trace);
                        continue;
                    }
                    // The entries as the dispatch reads them: T#s from the proved table base and extent.
                    match source {
                        Err(e) => out.push(word_reason::<OBSERVE>(&e, cx, evidence.as_deref())),
                        Ok(source) if matches!(source.addr, super::Addr::Known(_)) => {
                            let tbase = source.base;
                            let uses = crate::gpu::native_frame::issue::seam::ImageUses { reach: super::dispatch_reach(fetches.get(i), plan, |p| guest.prov(p, &user, code_base).ok()), ..image_uses.get(i).copied().unwrap_or_default() };
                            for k in 0..source.entries {
                                let mut tw = [0u32; 8];
                                let mut readable = true;
                                for (j, dw) in tw.iter_mut().enumerate() {
                                    match guest.word(tbase + 32 * k + 4 * j as u64) {
                                        Ok(v) => *dw = v,
                                        Err(e) => {
                                            out.push(word_reason::<OBSERVE>(&e, cx, evidence.as_deref()));
                                            readable = false;
                                            if !OBSERVE { break; }
                                        }
                                    }
                                }
                                if readable {
                                    // The run binds an entry that is not the stored program's kind of view as the null slot and names it only
                                    // if a lane selects it (`run`: `spec_fits`), so such an entry is no reason of the command; one that fits is
                                    // checked by every rule but the spec (which `table_entry_fits` is).
                                    if table_entry_fits(slot.map(|s| s.spec), &tw) {
                                        survey_image::<OBSERVE>(cx, &tw, false, true, uses, None, out, evidence.as_deref_mut());
                                    }
                                } else {
                                    any_unread = true;
                                    if !OBSERVE { break; }
                                    out.push(Reason::unknown(&format!("image_table_entry:{i}:{k}:words")));
                                }
                            }
                        }
                        Ok(_) => {}
                    }
                }
            }
        }
        if any_unread && !OBSERVE {
            out.push(Reason::unknown("descriptor_words"));
        }
        if replay && cx.unrun.unknown() > 0 && !unknown_writers_done {
            unknown_writers_done = true;
            out.push(Reason::with(refusal::UNRUN_WRITER_READ, true, if OBSERVE { Vec::new() } else { cx.unrun.unknown_roots() }));
        }
        let _ = unknown_writers_done;
    }

    /// The descriptors the program names and what each resolves to: words read as the walk reads them (the words a skipped
    /// command may have written, or the save does not prove, are the reasons), the V# and T# against the store's spec, the
    /// buffer's place, the image's and sampler's decode, and what the dispatch reads that nothing that ran proved.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::gpu::native_frame) fn survey_range_resources<const OBSERVE: bool>(
        &mut self, at: &At, regs: &Regs, cx: &mut Ctx<'_>, plan: &Plan, image_uses: &[crate::gpu::native_frame::issue::seam::ImageUses], fetches: &[Vec<crate::gpu::native_frame::images::Fetch>], slots: Option<&ComputeSlots>,
        fmt: &Result<rdna::translate::fmtplan::FormatPlan, &'static str>, user_sgprs: u32, code_base: u64, addressed: Option<bool>, wave64: bool,
        out: &mut Vec<Reason>, mut evidence: Option<&mut allwhy::Evidence>, watch: impl Watch,
    ) {
        let replay = cx.unrun.is_replay();
        let run_all = cx.unrun.run_all();
        let user: Vec<u32> = (0..user_sgprs).map(|i| regs.get(Space::Sh, REG_USER_DATA + i)).collect();
        // Read the same held run-all words with a private taint log. This
        // report never supplies a value for a missing arena dword and never
        // mutates the dispatch's execution or write-order state.
        let shadow_taint = std::cell::RefCell::new(Vec::new());
        let lax = (run_all && watch.enabled()).then_some(&shadow_taint);
        let guest = super::super::guest::GuestReader::<OBSERVE, _> { arena: cx.io.arena, stale: &self.stale, unrun: cx.unrun.book(), blanket: true, log: None, sub: cx.io.arena.submission(at.queue, at.submit), lax, watch };
        // Scalar loads: the words the SGPR block holds.
        for (load, (l, _)) in plan.loads.iter().zip(tr::load_offsets(plan)).enumerate() {
            watch.resource(load);
            if watch.enabled() {
                observe_dispatch_sgpr(&guest, l, &user, code_base);
                continue;
            }
            match guest.ptr_addr(&l.ptr, &user, code_base) {
                Ok(base) => {
                    watch.exact(R::SgprSource, true, Some(base));
                    for k in 0..l.dwords as u64 {
                        let word = guest.word(base + l.offset as u64 + 4 * k);
                        guest.word_result(R::SgprWord, k as u8, &word);
                        if let Err(w) = word {
                            out.push(word_reason::<OBSERVE>(&w, cx, evidence.as_deref()));
                            if !OBSERVE { break; }
                        }
                    }
                }
                Err(w) => {
                    watch.unknown(R::SgprSource, w.verdict);
                    out.push(word_reason::<OBSERVE>(&w, cx, evidence.as_deref()));
                }
            }
        }
        let recorded = super::super::ranges::RecordedBindings::new(plan);
        let mut backings = super::super::ranges::TableBackings::new(plan);
        let tables = plan.resources.iter().enumerate().filter(|(_, res)| res.kind == ResKind::ImageTable).map(|(i, _)| {
            watch.resource(i);
            let source = super::table_source(&guest, plan, i, &recorded, &user, code_base, &mut ());
            if let Ok(source) = &source {
                source.include_backing_with(&mut backings, plan, i, watch);
            }
            source
        }).collect::<Vec<_>>();
        let mut tables = tables.into_iter();
        let mut any_unread = false;
        let mut unknown_writers_done = false;
        for (i, res) in plan.resources.iter().enumerate() {
            watch.resource(i);
            let slot = slots.and_then(|slots| super::super::issue::allwhy::what_if::wifrange::evaluate_range!(
                watch, "compute/survey.rs::survey_resources", "binding.resource.slot",
                "the proven store binding list and resource index", super::resource_slot_evaluated, slots, i));
            if watch.enabled() {
                watch.under_predicate("compute/survey.rs::survey_resources", || {
                    if slots.is_some() {
                        watch.exact(R::ResourceSlot, slot.is_some(), Some(i as u64));
                        decisive_table_visit(watch, R::ResourceSlot, 0, "dispatch_resource_has_stored_slot", slot.is_some(), Some(i as u64));
                    } else {
                        watch.unknown(R::ResourceSlot, "dispatch_store_binding_unproved");
                    }
                });
            }
            if OBSERVE && slots.is_some() && slot.is_none() {
                out.push(Reason::own(refusal::SLOT_MISSING));
            }
            let mut w = [0u32; 8];
            let mut known = [None; 8];
            let mut readable = true;
            // Only the native global-binding route consumes a sibling span.
            let folded = if watch.enabled() && res.kind != ResKind::Global { backings.bytes(i) } else { backings.bytes_with(i, watch) };
            let table_bytes = match folded {
                Ok(bytes) => bytes,
                Err(name) => {
                    out.push(Reason::own(name));
                    if watch.enabled() && res.kind == ResKind::ImageTable {
                        let source = tables.next().expect("one result per table resource");
                        observe_range_table_rows(&guest, cx, source, i, slot.map(|s| s.spec), out, evidence.as_deref_mut().expect("run-all evidence"));
                    }
                    continue;
                }
            };
            for (k, p) in res.dwords.iter().take(8).enumerate().filter(|_| !matches!(res.kind, ResKind::ImageTable | ResKind::Global)) {
                let word = watch.under_predicate("compute/survey.rs::survey_resources", || {
                    guest.word_with_evidence(R::ResourceWord, k as u8, || {
                        super::super::issue::allwhy::what_if::wifrange::evaluate_range!(
                            watch, "compute/survey.rs::survey_resources", "binding.resource.word",
                            "the table's actual word provenance and register words", super::resource_word_evaluated,
                            || guest.prov(p, &user, code_base))
                    })
                });
                match word {
                    Ok(v) => {
                        w[k] = v;
                        if watch.enabled() { known[k] = Some(v); }
                    }
                    Err(e) => {
                        out.push(word_reason::<OBSERVE>(&e, cx, evidence.as_deref()));
                        readable = false;
                        if !OBSERVE { break; }
                    }
                }
            }
            if watch.enabled() {
                match res.kind {
                    ResKind::Buffer => {
                        super::super::fmtbuf::observe_vsharp_fields(known[3], watch);
                        if res.scalar {
                            if !readable {
                                super::super::ranges::observe_scalar_span([known[0], known[1], known[2], known[3]], watch);
                            }
                        } else {
                            super::super::fmtbuf::observe_vsharp_oob(known[2], known[3], watch);
                            if !readable {
                                super::super::ranges::observe_partial_vector_range(res, [known[0], known[1], known[2], known[3]], watch);
                            }
                        }
                        if res.formatted { super::super::fmtbuf::observe_vsharp_format(known[3], watch); }
                    }
                    ResKind::Image => {
                        let (degamma, no_degamma) = super::dispatch_degamma(fetches.get(i), plan, |p| guest.prov(p, &user, code_base).ok());
                        let uses = image_uses.get(i).map(|uses| super::super::issue::seam::ImageUses { degamma, no_degamma, ..*uses });
                        super::super::images::observe_texture_fields_in(known, uses, res.written, Some(&*cx.images), watch);
                    }
                    ResKind::Sampler => crate::gpu::native_pass::rres_sampler::observe_native_fields([known[0], known[1], known[2], known[3]], None, watch),
                    _ => {}
                }
            }
            if !readable {
                any_unread = true;
                if OBSERVE {
                    out.push(Reason::unknown(&format!("descriptor_bind:{i}:words")));
                }
                continue;
            }
            match res.kind {
                ResKind::Buffer | ResKind::Global => {
                    let (base, size, binding_proved) = if res.kind == ResKind::Buffer {
                        let v = Vsharp::decode(&w);
                        let mut binding_proved = false;
                        if let Some(slot) = slot {
                            let spec_matches = super::super::issue::allwhy::what_if::wifrange::evaluate_range!(
                                watch, "compute/survey.rs::survey_resources", "binding.resource.spec",
                                "the decoded buffer and selected stored resource spec", super::buffer_spec_evaluated,
                                res.formatted, &v, slot.spec);
                            binding_proved = watch.enabled() && spec_matches && slot.unsupported.is_none();
                            if watch.enabled() {
                                watch.under_predicate("compute/survey.rs::survey_resources", || {
                                    watch.exact(R::ResourceSpec, spec_matches, Some(i as u64));
                                    decisive_table_visit(watch, R::ResourceSpec, 0, "dispatch_buffer_spec_matches_stored_slot", spec_matches, Some(i as u64));
                                    // The shader's formatted bit decides which buffer spec is used.
                                    let raw = (buffer_spec(false, &v) == slot.spec) as u64;
                                    let formatted = (buffer_spec(true, &v) == slot.spec) as u64;
                                    watch.record(R::ResourceSpec, 1, RangeOutcome::Finite {
                                        encodings: 2, pass_bits: raw | (formatted << 1),
                                    }, Some(i as u64), Some("program_buffer_formatted_bit"));
                                });
                            }
                            if !spec_matches {
                                out.push(Reason::own(refusal::SPEC_DIFFERS));
                            }
                        }
                        if watch.enabled() && super::super::fmtbuf::swizzled(&v) && addressed.is_none() {
                            watch.unknown(R::BufferAddressed, "dispatch_store_addressing_unproved");
                            continue;
                        }
                        match super::buffer_range_watched(&v, res, addressed.unwrap_or(false), wave64, watch) {
                            Ok(size) => (if res.scalar { v.base & !3 } else { v.base }, size, binding_proved),
                            Err(name) => {
                                out.push(Reason::own(name));
                                continue;
                            }
                        }
                    } else {
                        match recorded.global_range(&guest, res, &user, code_base, table_bytes) {
                            Ok((base, size)) => (base, size, watch.enabled()
                                && slot.is_some_and(|slot| slot.spec == ResSpec::Global && slot.unsupported.is_none())),
                            Err(e) => {
                                out.push(word_reason::<OBSERVE>(&e, cx, evidence.as_deref()));
                                any_unread = true;
                                continue;
                            }
                        }
                    };
                    let len = match super::super::ranges::require_bytes_with(size, res.kind, watch) {
                        Ok(len) => len,
                        Err(name) => {
                            if binding_proved && addressed == Some(false) {
                                super::super::ranges::observe_missing_compute_storage(
                                    cx.io.arena, base, self.gpu.storage_align().max(4), self.gpu.max_range(), watch,
                                );
                            }
                            out.push(Reason::own(name));
                            continue;
                        }
                    };
                    let range = super::GuestRange { base, len };
                    if watch.enabled() && addressed.is_none() {
                        // Only the formatted-buffer observer uses these placements.
                        if res.kind != ResKind::Buffer || !res.formatted { continue; }
                        for (proof, storage) in [("store_uses_storage_buffer_descriptor", true), ("store_uses_buffer_device_address", false)] {
                            watch.under_proof(proof, || {
                                if let Ok(placed) = self.place_watched(cx.io.arena, range, storage, watch) {
                                    if res.kind == ResKind::Buffer && res.formatted {
                                        self.observe_texel_binding(i, &Vsharp::decode(&w), placed, fmt, slots, Some(!storage), watch);
                                    }
                                }
                            });
                        }
                        continue;
                    }
                    match self.place_watched(cx.io.arena, range, !addressed.unwrap_or(false), watch) {
                        Err(e) => out.push(hole_name(&e)),
                        Ok(placed) => {
                            if watch.enabled() {
                                if res.kind == ResKind::Buffer && res.formatted {
                                    self.observe_texel_binding(i, &Vsharp::decode(&w), placed, fmt, slots, addressed, watch);
                                }
                                continue;
                            }
                            if replay && res.read && placed.range.len > 0 && cx.unrun.covers(placed.range) {
                                out.push(Reason::with(refusal::UNRUN_WRITER_READ, true, if OBSERVE { evidence.as_deref().expect("run-all evidence").overlapping_writers(placed.range, true) } else { cx.unrun.roots_or_unknown(placed.range) }));
                            }
                            // A read over an image's memory is served by a sync of the image's guest bytes into the arena
                            // (`ImageStore::sync_to_arena`): the reason is what that would refuse by, and the save's GPU-image holes it serves
                            // are no reason.
                            let reads = res.read && placed.range.len > 0;
                            if OBSERVE && reads {
                                cx.images.observe_guest_sync_range(cx.io.arena, placed.range, evidence.as_deref_mut().expect("run-all evidence"));
                            }
                            let owed = !OBSERVE && reads && cx.images.guest_sync_owed(cx.io.arena, placed.range);
                            if owed {
                                if let Some(n) = cx.images.guest_sync_refusal(cx.io.arena, placed.range) {
                                    out.push(Reason::own(n));
                                }
                            }
                            if run_all && !res.written && placed.range.len > 0 {
                                let hole = cx.io.arena.save_hole(placed.range).filter(|k| !owed || !crate::gpu::native_frame::images::is_gpu_kind(k));
                                if let Some(kind) = hole {
                                    if !covered(&self.written, placed.range) {
                                        out.push(Reason::own(crate::gpu::native_frame::draw::save_kind_name(kind)));
                                    }
                                }
                            }
                        }
                    }
                }
                ResKind::Image => {
                    if watch.enabled() { continue; }
                    let uses = crate::gpu::native_frame::issue::seam::ImageUses { reach: super::dispatch_reach(fetches.get(i), plan, |p| guest.prov(p, &user, code_base).ok()), ..image_uses.get(i).copied().unwrap_or_default() };
                    survey_image::<OBSERVE>(cx, &w, res.written, res.read, uses, slot.map(|s| s.spec), out, evidence.as_deref_mut());
                    // A mip-selecting storage image: what its stores write must be proven (`mipproof.rs`).
                    if slot.is_some_and(|s| s.mips) {
                        let t = Tsharp::decode(&w);
                        if res.read {
                            out.push(Reason::own("storage_mips_read"));
                        }
                        if t.last_level < t.base_level || t.last_level - t.base_level >= tr::MIP_VIEWS {
                            out.push(Reason::own("storage_mips_views"));
                        }
                    }
                }
                ResKind::Sampler => {
                    if watch.enabled() { continue; }
                    let words = [w[0], w[1], w[2], w[3]];
                    if !OBSERVE {
                        if let Some(n) = cx.images.survey_sampler(&words, Default::default()) {
                            out.push(Reason::own(n));
                        }
                    } else if compare::reads_uses(words) {
                        out.push(Reason::unknown(&format!("sampler:{i}:view_use")));
                    } else if let Some(slots) = slots {
                        for row in compare::sampler_rows(slots, i) {
                            if let Some(n) = cx.images.survey_sampler_compare(&words, row.compare, Default::default()) {
                                out.push(Reason::own(n));
                            }
                        }
                    } else {
                        out.push(Reason::unknown(&format!("sampler:{i}:store_binding")));
                    }
                }
                ResKind::ImageTable => {
                    let source = tables.next().expect("one result per table resource");
                    if OBSERVE {
                        observe_range_table_rows(&guest, cx, source, i, slot.map(|s| s.spec), out, evidence.as_deref_mut().expect("run-all evidence"));
                        continue;
                    }
                    // The entries as the dispatch reads them: T#s from the proved table base and extent.
                    match source {
                        Err(e) => out.push(word_reason::<OBSERVE>(&e, cx, evidence.as_deref())),
                        Ok(source) if matches!(source.addr, super::Addr::Known(_)) => {
                            let tbase = source.base;
                            let uses = crate::gpu::native_frame::issue::seam::ImageUses { reach: super::dispatch_reach(fetches.get(i), plan, |p| guest.prov(p, &user, code_base).ok()), ..image_uses.get(i).copied().unwrap_or_default() };
                            for k in 0..source.entries {
                                let mut tw = [0u32; 8];
                                let mut readable = true;
                                for (j, dw) in tw.iter_mut().enumerate() {
                                    match guest.word(tbase + 32 * k + 4 * j as u64) {
                                        Ok(v) => *dw = v,
                                        Err(e) => {
                                            out.push(word_reason::<OBSERVE>(&e, cx, evidence.as_deref()));
                                            readable = false;
                                            if !OBSERVE { break; }
                                        }
                                    }
                                }
                                if readable {
                                    // The run binds an entry that is not the stored program's kind of view as the null slot and names it only
                                    // if a lane selects it (`run`: `spec_fits`), so such an entry is no reason of the command; one that fits is
                                    // checked by every rule but the spec (which `table_entry_fits` is).
                                    if table_entry_fits(slot.map(|s| s.spec), &tw) {
                                        survey_image::<OBSERVE>(cx, &tw, false, true, uses, None, out, evidence.as_deref_mut());
                                    }
                                } else {
                                    any_unread = true;
                                    if !OBSERVE { break; }
                                    out.push(Reason::unknown(&format!("image_table_entry:{i}:{k}:words")));
                                }
                            }
                        }
                        Ok(_) => {}
                    }
                }
            }
        }
        if any_unread && !OBSERVE {
            out.push(Reason::unknown("descriptor_words"));
        }
        if replay && cx.unrun.unknown() > 0 && !unknown_writers_done {
            unknown_writers_done = true;
            out.push(Reason::with(refusal::UNRUN_WRITER_READ, true, if OBSERVE { Vec::new() } else { cx.unrun.unknown_roots() }));
        }
        let _ = unknown_writers_done;
    }

}

fn only_buffer_records_unseen(unseen: u8, resource: &rdna::analysis::Resource) -> bool {
    unseen == 1 << 2 && resource.dwords.len() == 4
        && matches!(resource.dwords[2], rdna::analysis::Prov::Unknown | rdna::analysis::Prov::User(_))
        && [0, 1, 3].into_iter().all(|i| resource.dwords[i] != resource.dwords[2])
}

#[derive(Clone, Copy, Default)]
struct HeldBits {
    mask: u32,
    bits: u32,
}

impl HeldBits {
    fn hold(&mut self, mask: u32, bits: u32) -> Option<()> {
        if (self.bits ^ bits) & self.mask & mask != 0 {
            return None;
        }
        self.mask |= mask;
        self.bits |= bits & mask;
        Some(())
    }
}

/// Partition raw V# words, preserving every held word and shared source.
/// RDNA2 ISA 8.1.5 and Table 37 give these fields. The range producer does
/// not read the base (placement has its own predicate). Base bits can still
/// constrain the stride or count when their source is shared.
fn joint_buffer_range(
    words: &[u32; 8], unseen: u8, res: &rdna::analysis::Resource, addressed: bool, wave64: bool,
) -> ShadowOutcome {
    use rdna::analysis::{Prov, Ptr};
    if res.dwords.len() != 4 {
        return ShadowOutcome::Unresolved("buffer_descriptor_word_count_unproved");
    }
    let same_source = |a: &Prov, b: &Prov| {
        a == b && matches!(a, Prov::Const(_) | Prov::User(_) | Prov::Mem(Ptr::User(_) | Ptr::Pc(_), _))
    };
    let sources: [u8; 4] = std::array::from_fn(|i| {
        (0..i).find(|&j| same_source(&res.dwords[i], &res.dwords[j])).unwrap_or(i) as u8
    });
    // Unknown means the analysis has no source, not that two unknowns are
    // equal. A pointer-expression result has extra arithmetic constraints
    // that the whole-word equality model cannot recover.
    if res.dwords.iter().enumerate().any(|(i, p)| unseen & (1 << i) != 0
        && matches!(p, Prov::PtrLo(..) | Prov::PtrHi(..) | Prov::Table(..) | Prov::Mem(Ptr::Mem(..) | Ptr::Buffer(..), _)))
    {
        return ShadowOutcome::Unresolved("buffer_descriptor_source_relation_unproved");
    }
    let mut held = [HeldBits::default(); 4];
    for (i, &source) in sources.iter().enumerate() {
        if unseen & (1 << i) == 0 && held[source as usize].hold(u32::MAX, words[i]).is_none() {
            return ShadowOutcome::Unresolved("buffer_descriptor_source_versions_disagree");
        }
    }
    let (pass, fail) = joint_range_outcomes(held, sources, |v| super::buffer_range(v, res, addressed, wave64).is_ok());
    ShadowOutcome::WifComp(ShadowDomain::BufferJointRange { known: !unseen & 15, sources, pass, fail })
}

fn joint_range_outcomes(
    held: [HeldBits; 4], sources: [u8; 4], mut accepts: impl FnMut(&Vsharp) -> bool,
) -> (bool, bool) {
    use crate::gpu::desc::V_UNMAPPED_WORD3;
    const TYPE: u32 = 3 << 30;
    const SWIZZLE: u32 = 1 << 31;
    const STRIDE: u32 = 0x3fff << 16;
    const ADD_TID: u32 = 1 << 23;
    const SELECT: u32 = 3 << 28;
    const INDEX_STRIDE: u32 = 3 << 21;
    let [_, w1, w2, w3] = sources.map(usize::from);
    let (mut pass, mut fail) = (false, false);
    let mut probe = |field: [HeldBits; 4], count: u32| {
        let mut words = sources.map(|i| field[i as usize].bits);
        for (i, source) in sources.into_iter().enumerate() {
            if usize::from(source) == w2 {
                words[i] = count;
            }
        }
        if accepts(&Vsharp::decode(&words)) { pass = true } else { fail = true }
        pass && fail
    };

    // First set bit partitions nonzero TYPE and reserved fields. Their
    // result is independent of every other bit, even if those bits alias.
    let bad = TYPE | V_UNMAPPED_WORD3;
    let mut prior = 0;
    for bit in (0..32).map(|i| 1 << i).filter(|bit| bad & bit != 0) {
        let mut field = held;
        if field[w3].hold(prior | bit, bit).is_some() && probe(field, field[w2].bits) {
            return (true, true);
        }
        prior |= bit;
    }

    // On a valid word 3 the flags exhaust the inputs the range predicate
    // reads. Hold them first, so a shared word 1/2/3 cannot be varied
    // independently. With fixed stride the only varying acceptance check
    // is select 3: zero is special and nonzero records have a monotone
    // lower bound. Both feasible nonzero extremes suffice even for a sparse
    // mask left by correlations. Other selects only need stride mod 4.
    for sw in [0, SWIZZLE] {
        for tid in [0, ADD_TID] {
            for select in 0..4 {
                for index_stride in 0..4 {
                    let mut flags = held;
                    if flags[w3].hold(bad | ADD_TID | SELECT | INDEX_STRIDE, tid | select << 28 | index_stride << 21).is_none()
                        || flags[w1].hold(SWIZZLE, sw).is_none()
                    {
                        continue;
                    }
                    let stride_classes = if sw == 0 { 1 } else if select == 3 { 1 << 14 } else { 4 };
                    let mask = match stride_classes { 1 => 0, 4 => 3 << 16, _ => STRIDE };
                    let stride_classes = if flags[w1].mask & mask == mask {
                        let stride = (flags[w1].bits & mask) >> 16;
                        stride..stride + 1
                    } else {
                        0..stride_classes
                    };
                    for stride in stride_classes {
                        let mut field = flags;
                        if field[w1].hold(mask, stride << 16).is_none() {
                            continue;
                        }
                        let HeldBits { mask, bits } = field[w2];
                        if probe(field, bits) { return (true, true); }
                        let free = !mask;
                        if bits == 0 && free != 0 && probe(field, 1 << free.trailing_zeros()) {
                            return (true, true);
                        }
                        if free != 0 && probe(field, bits | free) { return (true, true); }
                    }
                }
            }
        }
    }
    (pass, fail)
}

#[cfg(test)]
#[test]
fn joint_buffer_range_preserves_affecting_bits_and_source_equalities() {
    use rdna::analysis::{Prov, ResKind, Resource};
    let res = Resource { kind: ResKind::Buffer, dwords: (0..4).map(Prov::User).collect(),
        written: false, read: true, formatted: false, atomic: false, table: None, extent: None,
        proven_extent: Some(4), proven_index: 0, proven_voffset: 4, proven_soffset: 0, scalar: false };
    let accepts = |v: &Vsharp| super::buffer_range(v, &res, true, false).is_ok();
    // When a swizzled stride word also supplies NUM_RECORDS, the
    // SWIZZLE_ENABLE bit is a lower bound on the raw count. An independent
    // count of one would trigger a refusal, but cannot occur in that case.
    let sw = HeldBits { mask: 0xBFFF_0000, bits: 0x8004_0000 };
    let select3 = HeldBits { mask: u32::MAX, bits: 3 << 28 };
    let held = [HeldBits::default(), sw, HeldBits::default(), select3];
    assert_eq!(joint_range_outcomes(held, [0, 1, 1, 3], accepts), (true, false));
    assert_eq!(joint_range_outcomes(held, [0, 1, 2, 3], accepts), (true, true));

    // Compare with brute force on all completions of several sparse
    // masks. Take every select, index-stride, TYPE and ADD_TID value,
    // including jointly unproved count/stride and every stride residue.
    for swizzle in 0..=1 {
        for tid in 0..=1 {
            for select in 0..4 {
                for index_stride in 0..4 {
                    for typ in 0..4 {
                        let word3 = typ << 30 | select << 28 | tid << 23 | index_stride << 21;
                        let base = swizzle << 31 | 0x40000;
                        let mut expected = (false, false);
                        for stride_low in 0..4 {
                            for count in 0..=7 {
                                let word1 = base | stride_low << 16;
                                let result = accepts(&Vsharp::decode(&[u32::MAX, word1, count, word3]));
                                expected.0 |= result;
                                expected.1 |= !result;
                            }
                        }
                        let fields = [HeldBits { mask: u32::MAX, bits: u32::MAX },
                            HeldBits { mask: !(3 << 16), bits: base }, HeldBits { mask: !7, bits: 0 },
                            HeldBits { mask: u32::MAX, bits: word3 }];
                        assert_eq!(joint_range_outcomes(fields, [0, 1, 2, 3], accepts), expected);
                    }
                }
            }
        }
    }
}

fn observe_table_rows<const OBSERVE: bool, const WHAT_IF: bool>(
    guest: &super::super::guest::GuestReader<'_, OBSERVE>, cx: &Ctx<'_>,
    source: Result<super::TableSource, Why>, index: usize,
    out: &mut Vec<Reason>, evidence: &mut allwhy::Evidence, trace: &mut ShadowTrace<'_, WHAT_IF>,
) {
    let table = index as u64;
    let source = match source {
        Ok(source) => source,
        Err(why) => {
            evidence.reason(word_reason::<true>(&why, cx, Some(evidence)));
            evidence.unevaluated(format!("image_table:{index}:extent"));
            trace.native_result(ShadowCheck::TableExtent, table, 0, &Err::<(), _>(why.verdict));
            return;
        }
    };
    let (base, n) = (source.base, source.entries);
    let gate = super::super::bindless::table_gate(n);
    trace.native_result(ShadowCheck::TableExtent, table, 0, &gate);
    if let Err(name) = gate {
        evidence.failure(name);
    }
    let device_address = matches!(source.addr, Addr::Gpu(_));
    trace.indexed(ShadowCheck::TableAddress, table, 0, if device_address {
        ShadowOutcome::Unresolved("device_table_address")
    } else {
        ShadowOutcome::Exact(true)
    }, None);
    if device_address {
        evidence.unevaluated(format!("image_table:{index}:device_address"));
        return;
    }
    let device_words = guest.gpu_written(base, 32 * n);
    trace.indexed(ShadowCheck::TableWords, table, 0, if device_words {
        ShadowOutcome::Unresolved("device_table_words")
    } else {
        ShadowOutcome::Exact(true)
    }, None);
    if device_words {
        evidence.unevaluated(format!("image_table:{index}:device_words"));
        return;
    }
    for k in 0..n {
        let mut words = [0; 8];
        let mut known = true;
        let entry = table << 32 | k;
        for (j, word) in words.iter_mut().enumerate() {
            let result = guest.word(base + 32 * k + 4 * j as u64);
            trace.native_result(ShadowCheck::TableWord, entry, j as u8, &result.as_ref().map_err(|why| why.verdict));
            match result {
                Ok(w) => *word = w,
                Err(why) => {
                    if why.verdict == refusal::DESC_NOT_PROVEN {
                        out.push(word_reason::<true>(&why, cx, Some(evidence)));
                    }
                    known = false;
                }
            }
        }
        if known {
            // A bad entry is a null slot. The ring names it if an executed lane selects it.
            let t = Tsharp::decode(&words);
            if t.base == 0 || image_spec(&t).is_err() {
                trace.indexed(ShadowCheck::TableSelection, entry, 0, ShadowOutcome::Unresolved("null_slot_selection_on_device"), None);
                evidence.unevaluated(format!("image_table:{index}:{k}:null_slot_selected"));
            } else {
                trace.indexed(ShadowCheck::TableSelection, entry, 0, ShadowOutcome::NotApplicable("entry_not_null_or_unproved"), None);
            }
        } else {
            trace.indexed(ShadowCheck::TableSelection, entry, 0, ShadowOutcome::Unresolved("unproved_slot_selection_on_device"), None);
            evidence.unevaluated(format!("image_table:{index}:{k}:unproved_slot_selected"));
        }
    }
}

fn prov_registers_proved(prov: &rdna::analysis::Prov, regs: &Regs) -> bool {
    use rdna::analysis::Prov;
    match prov {
        Prov::User(index) => regs.proven_addr(sh_address(REG_USER_DATA + u32::from(*index))),
        Prov::Mem(ptr, _) | Prov::PtrLo(ptr, _) | Prov::PtrHi(ptr, _) => ptr_registers_proved(ptr, regs),
        _ => true,
    }
}

fn ptr_registers_proved(ptr: &rdna::analysis::Ptr, regs: &Regs) -> bool {
    use rdna::analysis::Ptr;
    match ptr {
        Ptr::User(index) => (0..2).all(|offset| regs.proven_addr(sh_address(REG_USER_DATA + u32::from(*index) + offset))),
        Ptr::Mem(ptr, _) => ptr_registers_proved(ptr, regs),
        Ptr::Buffer(words, _) => words.iter().all(|word| prov_registers_proved(word, regs)),
        Ptr::Pc(_) => regs.proven_addr(sh_address(REG_PGM_LO)) && regs.proven_addr(sh_address(REG_PGM_LO + 1)),
    }
}

pub(in crate::gpu::native_frame) fn observe_dispatch_sgpr<const OBSERVE: bool>(
    guest: &super::super::guest::GuestReader<'_, OBSERVE, impl Watch>, load: &rdna::analysis::ScalarLoad,
    user: &[u32], code_base: u64,
) {
    let watch = guest.watch;
    let base = match guest.chain_ptr(&load.ptr, user, code_base) {
        Ok(Addr::Known(base)) => {
            watch.exact(R::SgprSource, true, Some(base));
            base.checked_add(u64::from(load.offset))
        }
        Ok(Addr::Gpu(chain)) => {
            watch.exact(R::SgprSource, true, Some(chain.base));
            watch.under_predicate("compute/survey.rs::observe_dispatch_sgpr", || {
                watch.route(R::SgprDevice, true, "sgpr_load_pointer_chain");
            });
            None
        }
        Err(why) => {
            watch.record(R::SgprSource, 0, RangeOutcome::Exact(false), why.addr, Some(why.verdict));
            None
        }
    };
    let len = 4 * u64::from(load.dwords);
    super::super::ranges::observe_guest_range(base, Some(len), watch);
    let Some(base) = base.filter(|base| base.checked_add(len).is_some()) else {
        for word in 0..load.dwords {
            watch.unknown_payload(R::SgprWord, word as u8, None);
        }
        return;
    };
    // The dispatch hands the whole load to the resolver on any device
    // overlap. A neighboring CPU word may still be evaluated separately
    // under an explicit same-version premise, never as the actual load.
    let device_span = guest.gpu_written(base, len);
    watch.under_predicate("compute/survey.rs::observe_dispatch_sgpr", || {
        watch.route(R::SgprDevice, device_span, "sgpr_copy_entire_load_on_device");
        decisive_table_visit(watch, R::SgprDevice, 0, "known_sgpr_span_requires_device_load", device_span, Some(base));
    });
    for word in 0..load.dwords {
        let address = base + 4 * u64::from(word);
        if !device_span {
            let _ = guest.word_with_evidence(R::SgprWord, word as u8, || guest.word(address));
        } else if guest.gpu_written(address, 4) {
            watch.unknown_payload(R::SgprWord, word as u8, Some(address));
        } else {
            watch.under_proof("ordered_device_load_has_same_version_as_cpu_word", || {
                let _ = guest.word_with_evidence(R::SgprWord, word as u8, || guest.word(address));
            });
        }
    }
}

pub(in crate::gpu::native_frame) fn observe_range_table_rows<const OBSERVE: bool>(
    guest: &super::super::guest::GuestReader<'_, OBSERVE, impl Watch>, cx: &Ctx<'_>,
    source: Result<super::TableSource, Why>, index: usize, spec: Option<ResSpec>,
    out: &mut Vec<Reason>, evidence: &mut allwhy::Evidence,
) {
    let watch = guest.watch;
    let source = match source {
        Ok(source) => {
            watch.under_predicate("compute/survey.rs::observe_table_rows", || {
                watch.exact(R::TableProof, true, Some(source.entries));
                decisive_table_visit(watch, R::TableProof, 0, "dispatch_table_source_allows_row_traversal", true, Some(source.entries));
            });
            source
        }
        Err(why) => {
            watch.under_predicate("compute/survey.rs::observe_table_rows", || {
                watch.record(R::TableProof, 0, RangeOutcome::Exact(false), why.addr, Some(why.verdict));
                decisive_table_visit(watch, R::TableProof, 0, "dispatch_table_source_allows_row_traversal", false, why.addr);
            });
            if watch.enabled() && super::table_can_be_empty(why.verdict) {
                // These are the fallback's slots. A repaired extent has its
                // own length/domain checks and cannot inherit this outcome.
                watch.under_proof("run_all_uses_zero_proved_table_entries", || {
                    super::super::issue::allwhy::what_if::wifrange::selection::index_domain(0, watch);
                });
            }
            evidence.reason(word_reason::<true>(&why, cx, Some(evidence)));
            evidence.unevaluated(format!("image_table:{index}:extent"));
            return;
        }
    };
    if watch.enabled() {
        let _ = super::read_table_with_spec(guest, source, true, spec);
        return;
    }
    let (base, n) = (source.base, source.entries);
    if let Err(name) = super::super::bindless::table_gate(n) {
        evidence.failure(name);
    }
    if matches!(source.addr, Addr::Gpu(_)) {
        evidence.unevaluated(format!("image_table:{index}:device_address"));
        return;
    }
    if guest.gpu_written(base, 32 * n) {
        evidence.unevaluated(format!("image_table:{index}:device_words"));
        return;
    }
    for k in 0..n {
        let mut words = [0; 8];
        let mut known = true;
        for (j, word) in words.iter_mut().enumerate() {
            match guest.word(base + 32 * k + 4 * j as u64) {
                Ok(w) => *word = w,
                Err(why) => {
                    if why.verdict == refusal::DESC_NOT_PROVEN {
                        out.push(word_reason::<true>(&why, cx, Some(evidence)));
                    }
                    known = false;
                }
            }
        }
        if known {
            // A bad entry is a null slot. The ring names it if an executed lane selects it.
            let t = Tsharp::decode(&words);
            if t.base == 0 || image_spec(&t).is_err() {
                evidence.unevaluated(format!("image_table:{index}:{k}:null_slot_selected"));
            }
        } else {
            evidence.unevaluated(format!("image_table:{index}:{k}:unproved_slot_selected"));
        }
    }
}

fn lookup<const OBSERVE: bool>(cx: &Ctx<'_>, id: &ComputeId, route: ComputeLookup<'_>) -> Result<CsProgram, &'static str> {
    if OBSERVE {
        cx.shaders.observe_compute(id, route)
    } else {
        match route {
            ComputeLookup::Id => cx.shaders.compute(id),
            ComputeLookup::Header(header) => cx.shaders.compute_by_header(id, header),
            ComputeLookup::Specs(specs, addresses) => cx.shaders.compute_for(id, specs, addresses),
        }
    }
}

fn observe_register_fields(regs: &Regs, prog: Option<&CsProgram>, initiator: u32, out: &mut Vec<Reason>) {
    for f in FIELDS.iter().filter(|f| f.space == Space::Sh) {
        if !matches!(f.rule, FieldRule::Undefined | FieldRule::AtMost(_) | FieldRule::Unmodeled(_) | FieldRule::NoEffectWithoutTrap | FieldRule::Program) {
            continue;
        }
        if !regs.proven_addr(f.address()) || (matches!(f.rule, FieldRule::Program) && prog.is_none()) {
            out.push(Reason::unknown(&format!("compute_field:{}", f.name)));
        } else if let Some((name, _)) = field_refusal(regs, f, prog) {
            out.push(Reason::own(name));
        }
    }
    if let Some(prog) = prog {
        if let Some((name, _)) = vgpr_refusal(regs.get(Space::Sh, REG_RSRC1) & checks().vgpr_mask, prog, initiator & INITIATOR_W32 == 0) {
            out.push(Reason::own(name));
        }
    } else {
        out.push(Reason::unknown("compute_vgpr_allocation:store_program"));
    }
}

/// Use the same strict field predicate for a concrete register and the source-defined domain.
pub(in crate::gpu::native_frame) fn what_if_register_fields(scope: &mut ShadowScope, at: At, regs: &Regs, prog: Option<&CsProgram>, initiator: u32) {
    const { assert!(FIELDS.len() <= 256); }
    for (part, f) in FIELDS.iter().enumerate().filter(|(_, f)| f.space == Space::Sh) {
        let known = regs.proven_addr(f.address());
        let (name, outcome) = match f.rule {
            FieldRule::Undefined => (refusal::REG_FIELD_UNDEFINED, ShadowOutcome::MaskEqual { mask: f.mask(), expected: 0 }),
            FieldRule::Unmodeled(want) => (refusal::REG_FIELD_UNMODELED, ShadowOutcome::MaskEqual { mask: f.mask(), expected: want << f.lo }),
            FieldRule::AtMost(limit) => (refusal::REG_FIELD_UNDEFINED, ShadowOutcome::Finite {
                encodings: 1 << f.bits,
                pass_bits: u64::MAX >> (63 - limit),
            }),
            FieldRule::NoEffectWithoutTrap => (refusal::REG_FIELD_UNDEFINED, ShadowOutcome::WifComp(
                ShadowDomain::TrapOrZero { trap: rdna::translate::RSRC2_TRAP_PRESENT, field: f.mask() },
            )),
            FieldRule::Program => (refusal::FLOAT_MODE_DIFFERS, prog.map_or(
                ShadowOutcome::Unresolved("stored_program_rsrc1_unavailable"),
                |prog| ShadowOutcome::MaskEqual { mask: f.mask(), expected: prog.rsrc1 & f.mask() },
            )),
            _ => continue,
        };
        let word = known.then(|| regs.get(Space::Sh, f.index));
        let outcome = if known && !matches!(outcome, ShadowOutcome::Unresolved(_)) {
            ShadowOutcome::Exact(field_refusal(regs, f, prog).is_none())
        } else {
            outcome
        };
        scope.native(at, ShadowCheck::RegisterField.rule(), part as u8, outcome,
            word.map(|word| u64::from((word & f.mask()) >> f.lo)), Some(name));
    }
    let wave64 = initiator & INITIATOR_W32 == 0;
    let mask = checks().vgpr_mask;
    let value = regs.proven_addr(sh_address(REG_RSRC1)).then(|| regs.get(Space::Sh, REG_RSRC1) & mask);
    let (outcome, name) = match (value, prog) {
        (Some(value), Some(prog)) => {
            let failure = vgpr_refusal(value, prog, wave64);
            (ShadowOutcome::Exact(failure.is_none()), failure.map(|(name, _)| name))
        }
        (None, Some(prog)) => {
            let pass_bits = (0..=mask).fold(0, |bits, field| {
                bits | (u64::from(vgpr_refusal(field, prog, wave64).is_none()) << field)
            });
            (ShadowOutcome::Finite { encodings: (mask + 1) as u8, pass_bits }, Some(refusal::VGPR_BEYOND_ALLOCATION))
        }
        (_, None) => (ShadowOutcome::Unresolved("stored_program_vgpr_extent_unavailable"), None),
    };
    scope.native(at, ShadowCheck::RegisterVgpr.rule(), 0, outcome, value.map(u64::from), name);
}

/// Whether an entry of an image table (the T# words `w`) is one the dispatch binds as its resource's view, by the rule the run applies
/// to every entry (`compute::spec_fits` on `image_spec`): the T#'s own spec is the stored program's, or of the same dimension where the
/// program takes any class. An entry whose type no image has, or a resource with no stored spec, stands as it did (it is checked).
/// Vulkan: a descriptor "that is not dynamically used need not contain valid descriptors" (`VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT`),
/// and an accessed view's `viewType` "must match the Dim operand of the OpTypeImage" (VUID-vkCmdDispatch-viewType-07752): an entry of
/// another dimension is not bound as a view, and the shader's lane that selects it names itself.
fn table_entry_fits(spec: Option<ResSpec>, w: &[u32; 8]) -> bool {
    match (spec, image_spec(&Tsharp::decode(w))) {
        (Some(want), Ok(have)) => super::spec_fits(want, have),
        _ => true,
    }
}

/// What a refused word read is, as a reason: a word a skipped command may have written is a cascade one; a word the save
/// does not prove is named by the save's own kind; any other refusal (a word a shader of the frame wrote included) by its own name.
fn word_reason<const OBSERVE: bool>(w: &Why, cx: &Ctx<'_>, evidence: Option<&allwhy::Evidence>) -> Reason {
    if w.verdict == refusal::UNRUN_WRITER_READ {
        let roots = w.addr.map(|base| {
            let range = GuestRange { base, len: 4 };
            if OBSERVE { evidence.expect("run-all evidence").overlapping_writers(range, true) } else { cx.unrun.roots_or_unknown(range) }
        }).unwrap_or_default();
        return Reason::with(refusal::UNRUN_WRITER_READ, true, roots);
    }
    Reason::own(w.hole.clone())
}

fn hole_name(w: &Why) -> Reason {
    Reason::own(w.hole.clone())
}

/// The reasons one image bound by a dispatch (a T# of a descriptor or a table entry) fails for on its own: its spec against the
/// store's, what the image store refuses it by, and the contents it reads that nothing that ran proved.
fn survey_image<const OBSERVE: bool>(cx: &Ctx<'_>, w: &[u32; 8], written: bool, read: bool, uses: crate::gpu::native_frame::issue::seam::ImageUses, spec: Option<ResSpec>, out: &mut Vec<Reason>, mut evidence: Option<&mut allwhy::Evidence>) {
    let replay = cx.unrun.is_replay();
    let run_all = cx.unrun.run_all();
    let t = Tsharp::decode(w);
    match image_spec(&t) {
        Err(n) => out.push(Reason::own(n)),
        Ok(want) => {
            if let Some(spec) = spec {
                if if OBSERVE { !super::spec_fits(spec, want) } else { want != spec } {
                    out.push(Reason::own(refusal::SPEC_DIFFERS));
                }
            }
        }
    }
    if OBSERVE {
        cx.images.observe_texture(cx.io.arena, w, written, uses, evidence.as_deref_mut().expect("run-all evidence"));
    } else {
        for name in cx.images.survey_texture(w, written, uses) {
            out.push(Reason::own(name));
        }
    }
    if replay {
        let bytes = crate::gpu::native_frame::images::texture_bytes(w).ok();
        if let Some(r) = bytes.filter(|&r| cx.unrun.covers_memory(r)) {
            let roots = if OBSERVE { evidence.as_deref().expect("run-all evidence").overlapping_writers(r, false) } else { crate::gpu::native_frame::draw::image_roots(cx, t.base, bytes) };
            out.push(Reason::with(hole::READ_BEFORE_WRITE, true, roots));
        }
        let (lo, hi) = if written { (t.base_level, t.base_level) } else { uses.reach.levels(t.base_level, t.last_level, t.min_lod) };
        if read {
            let layers = crate::gpu::native_frame::images::texture_layers(w);
            if OBSERVE {
                cx.images.observe_image_reads(t.base, lo, hi, layers, evidence.expect("run-all evidence"));
            } else {
                if let Some((name, _, refused)) = cx.images.unproven_contents_why(t.base, lo, hi, layers) {
                    let roots = if refused { crate::gpu::native_frame::draw::image_roots(cx, t.base, bytes) } else { Vec::new() };
                    out.push(Reason::with(name, refused, roots));
                }
            }
            if run_all {
                if let Some(roots) = cx.unrun.image_taint_roots(t.base) {
                    out.push(Reason::with(hole::READ_BEFORE_WRITE, true, roots));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rdna::translate::{ImageDim, NumClass};

    fn entry(ty: u32) -> [u32; 8] {
        [0, 56 << 20, 0, ty << 28, 0, 0, 0, 0]
    }

    /// RDNA2 ISA T# type: 9 is 2D, 11 is cube. A table of cubes and the game's 2D placeholder, against a cube spec: the cubes fit, the
    /// placeholder does not (it is the null slot in the run, no reason of the command); a cube array spec takes a cube; a table with no
    /// stored spec checks every entry; and the one-image path is not this function (a plain image with another type still differs).
    #[test]
    fn a_table_entry_of_another_dimension_is_not_a_reason_and_one_that_fits_is_checked() {
        let cube = |class| ResSpec::Image { dim: ImageDim::Cube, class, depth: false };
        let have = image_spec(&Tsharp::decode(&entry(11))).unwrap();
        let ResSpec::Image { class, .. } = have else { panic!("{have:?}") };
        assert!(table_entry_fits(Some(cube(class)), &entry(11)));
        assert!(!table_entry_fits(Some(cube(class)), &entry(9)));
        assert!(table_entry_fits(Some(ResSpec::Image { dim: ImageDim::CubeArray, class, depth: false }), &entry(11)));
        assert!(table_entry_fits(Some(ResSpec::Image { dim: ImageDim::Cube, class: NumClass::Any, depth: false }), &entry(11)));
        assert!(table_entry_fits(None, &entry(9)));
    }
}
