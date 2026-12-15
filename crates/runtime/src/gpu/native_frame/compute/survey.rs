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
        let plan = match self.observed_plan(cx.io.arena, program, code_base, rsrc2, super::tid_seeds(regs)) {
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
                        (REG_RSRC2, rsrc2_compare_mask(p.rsrc2), p.rsrc2 & rsrc2_compare_mask(p.rsrc2)),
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
                if local != p.object.local_size || !rsrc2_matches_header(regs.get(Space::Sh, REG_RSRC2), p.rsrc2) {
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
                if matches!(r.spec, ResSpec::Image { dim: ImageDim::D3OrD2, .. }) {
                    if !runtime_rows(&analysed, prog.object.bindless, s, r.res as usize) {
                        out.push(Reason::own(refusal::SPEC_DIFFERS));
                    } else {
                        // Both declarations are proven. The resource walk checks the actual T#.
                        continue;
                    }
                }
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
        &self, at: &At, packet: &DispatchPacket, regs: &Regs, cx: &mut Ctx<'_>,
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
            let carried = LiveWordLog::default();
            let guest = Guest { arena: cx.io.arena, stale: &self.stale, unrun: cx.unrun.book(), blanket: true,
                log: None, sub: cx.io.arena.submission(at.queue, at.submit), lax: live_word_log(&cx.unrun, &carried), watch: () };
            let word = |address| {
                let before = guest.carried_len();
                let word = guest.word(address).map_err(|why| why.verdict);
                carried.borrow().get(before).map_or(word, |&(_, why)| Err(why))
            };
            trace.copy_proof(shape, &known, rsrc2, groups, local, whole, &word);
            note_carried(&mut cx.unrun, false, carried.into_inner(), &[]);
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
        let carried = LiveWordLog::default();
        let guest = super::super::guest::GuestReader::<OBSERVE> { arena: cx.io.arena, stale: &self.stale,
            unrun: cx.unrun.book(), blanket: true, log: None, sub: cx.io.arena.submission(at.queue, at.submit),
            lax: live_word_log(&cx.unrun, &carried), watch: () };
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
            let mut invalid_pointer = 0u8;
            for (k, p) in res.dwords.iter().take(8).enumerate().filter(|_| !matches!(res.kind, ResKind::ImageTable | ResKind::Global)) {
                let word = guest.prov(p, &user, code_base);
                if trace.scope().is_some() {
                    let registers_known = prov_registers_proved(p, regs);
                    if !registers_known || word.is_err() {
                        unseen |= 1 << k;
                    }
                    if registers_known {
                        if word.as_ref().is_err_and(|err| err.verdict == refusal::POINTER_HIGH_BITS) {
                            invalid_pointer |= 1 << k;
                        }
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
                if invalid_pointer & 0b1110 != 0 {
                    trace.indexed(ShadowCheck::BufferRange, resource, 0,
                        ShadowOutcome::NotApplicable("descriptor_source_pointer_encoding_refused"), None);
                } else if only_buffer_records_unseen(unseen, res) {
                    let domain = buffer_record_domain(&Vsharp::decode(&w), res, addressed, wave64);
                    if let Some(scope) = trace.scope() {
                        scope.compute_partition(dispatch_seal::VSHARP_RANGE, "V# NUM_RECORDS");
                    }
                    trace.indexed(ShadowCheck::BufferRange, resource, 0, ShadowOutcome::WifComp(domain), None);
                } else {
                    let partition = joint_buffer_range(&w, unseen, res,
                        |ptr| buffer_pointer_input(&guest, regs, &user, code_base, ptr),
                        |ptr, offset| buffer_memory_input(&guest, regs, &user, code_base, ptr, offset),
                        |v| super::buffer_range(v, res, addressed, wave64).is_ok());
                    match partition {
                        Ok(BufferPartitions { separated: domain, unknown_aliases: false, .. }) => {
                            if let Some(scope) = trace.scope() {
                                scope.compute_partition(dispatch_seal::VSHARP_RANGE, "ordered V# tuple");
                            }
                            trace.indexed(ShadowCheck::BufferRange, resource, 0, ShadowOutcome::WifComp(domain), None);
                        }
                        Ok(BufferPartitions { separated, overlapping, .. }) => {
                            if let Some(scope) = trace.scope() {
                                for (domain, guard) in [
                                    (Some(separated), "Vsharp_no_additional_source_byte_aliases"),
                                    (overlapping, "Vsharp_additional_source_byte_aliases"),
                                ] {
                                    if let Some(domain) = domain {
                                        scope.guarded(*at, guard, |scope| {
                                            scope.compute_partition(dispatch_seal::VSHARP_RANGE, guard);
                                            scope.named(*at, ShadowCheck::BufferRange.rule(), 0, ShadowOutcome::WifComp(domain),
                                                Some(resource), None);
                                        });
                                    }
                                }
                            }
                            if let Some(evidence) = evidence.as_deref_mut() {
                                for (word, source) in res.dwords.iter().enumerate().filter(|(_, p)| matches!(p,
                                    rdna::analysis::Prov::Mem(..) | rdna::analysis::Prov::PtrLo(..) | rdna::analysis::Prov::PtrHi(..)))
                                {
                                    evidence.unevaluated(format!("buffer:{i}:V#_dword_{word}:command_entry_source_address:{source:?}"));
                                }
                            }
                        }
                        Err(reason) => {
                            trace.indexed(ShadowCheck::BufferRange, resource, 0, ShadowOutcome::Unresolved(reason), None);
                            if let Some(evidence) = evidence.as_deref_mut() {
                                for (word, source) in res.dwords.iter().enumerate().filter(|(i, _)| unseen & (1 << i) != 0) {
                                    evidence.unevaluated(format!("buffer:{i}:V#_dword_{word}:{reason}:needs_{source:?}"));
                                }
                            }
                        }
                    }
                }
            }
            if WHAT_IF && !matches!(res.kind, ResKind::ImageTable | ResKind::Global) {
                let outcome = if readable && !descriptor_known {
                    ShadowOutcome::Unresolved("descriptor_register_words_unproved")
                } else {
                    ShadowOutcome::Exact(readable)
                };
                trace.indexed(ShadowCheck::DescriptorBind, resource, 0, outcome, None);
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
                        let v = if res.scalar { Vsharp::decode(&w) } else { Vsharp::decode_bound(&w) };
                        if let Some(slot) = slot {
                            let same = buffer_spec(res.formatted, &v) == slot.spec;
                            if descriptor_known {
                                if let Some(scope) = trace.scope() {
                                    scope.compute_estimate(dispatch_seal::BUFFER_SPEC, same, "surveyed V# and store slot");
                                }
                                trace.indexed(ShadowCheck::BufferSpec, resource, 0, ShadowOutcome::Exact(same), Some(refusal::SPEC_DIFFERS));
                            }
                            if !same {
                                out.push(Reason::own(refusal::SPEC_DIFFERS));
                            }
                        }
                        let range = if WHAT_IF && descriptor_known {
                            let range = super::buffer_range(&v, res, addressed, wave64);
                            if let Some(scope) = trace.scope() {
                                scope.compute_estimate(dispatch_seal::VSHARP_RANGE, range.is_ok(),
                                    "surveyed V#, resource use, and wave size");
                            }
                            trace.indexed(ShadowCheck::BufferRange, resource, 0, ShadowOutcome::Exact(range.is_ok()),
                                range.as_ref().err().copied());
                            range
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
                        if WHAT_IF && descriptor_known {
                            let missing = range.as_ref().err().and_then(|err| match err.verdict {
                                refusal::DESC_GPU_GLOBAL_POINTER => Some("global_range_needs_command_entry_pointer_pair"),
                                refusal::DESC_NOT_PROVEN | refusal::DESC_GPU_WRITTEN_LOAD | refusal::UNRUN_WRITER_READ
                                | crate::gpu::native_frame::issue::seam::hole::ARENA_GAP =>
                                    Some("global_range_needs_command_entry_pointer_dword"),
                                _ => None,
                            });
                            if let Some(reason) = missing {
                                trace.indexed(ShadowCheck::BufferRange, resource, 0, ShadowOutcome::Unresolved(reason), None);
                                if let (Some(evidence), Err(err)) = (evidence.as_deref_mut(), &range) {
                                    evidence.unevaluated(format!("global:{i}:range:{reason}:source={:?}:address={:#x?}", res.dwords, err.addr));
                                }
                                if let Some(scope) = trace.scope() {
                                    let proof = self.observe_global_placement(
                                        &guest, &recorded, plan, res, regs, &user, code_base,
                                        table_bytes, addressed, *at, resource, scope,
                                    );
                                    if let Some(evidence) = evidence.as_deref_mut() {
                                        match &proof {
                                            Ok(input) if !input.is_empty() => evidence.unevaluated(format!("global:{i}:actual_lookup_needs:{input}")),
                                            Err(reason) => evidence.unevaluated(format!("global:{i}:lookup_partition:{reason}")),
                                            _ => {}
                                        }
                                    }
                                    if let Err(reason) = proof {
                                        trace.indexed(ShadowCheck::BufferPlace, resource, 1, ShadowOutcome::Unresolved(reason), None);
                                    }
                                }
                            } else {
                                trace.indexed(ShadowCheck::BufferRange, resource, 0, ShadowOutcome::Exact(range.is_ok()),
                                    range.as_ref().err().map(|err| err.verdict));
                            }
                        } else if WHAT_IF {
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
                        trace.indexed(ShadowCheck::BufferSize, resource, 0, ShadowOutcome::Exact(length.is_ok()), length.as_ref().err().copied());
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
                        (WHAT_IF && descriptor_known && res.kind == ResKind::Global).then_some((&mut *trace, resource, true, None)), (), ());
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
                            trace.indexed(ShadowCheck::BufferWriter, resource, 0, writer_outcome, Some(refusal::UNRUN_WRITER_READ));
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
                    // The complete program survey has already checked the pair and instruction
                    // forms. Do not apply this to table entries or the range-only observer.
                    let mut spec = slot.map(|s| s.spec);
                    if spec == Some(RUNTIME_IMAGE) {
                        let t = Tsharp::decode(&w);
                        let actual = image_spec(&t).ok();
                        if actual.and_then(|a| runtime_dimension(&w, &t, a)).is_some()
                            && res.dwords.iter().all(|p| prov_registers_proved(p, regs))
                            && plan.inst_res.values().filter(|&&(img, _)| img == i).all(|&(_, sampler)| {
                                sampler.and_then(|s| plan.resources.get(s)).is_some_and(|s|
                                    s.dwords.iter().all(|p| prov_registers_proved(p, regs)))
                            })
                        {
                            spec = actual;
                        } else {
                            out.push(Reason::own(refusal::SPEC_DIFFERS));
                        }
                    }
                    survey_image::<OBSERVE>(cx, at, &w, res.written, res.read, uses, spec, out, evidence.as_deref_mut());
                    // A mip-selecting storage image: what its stores write must be proven (`mipproof.rs`).
                    if slot.is_some_and(|s| s.mips) {
                        let t = Tsharp::decode(&w);
                        let may_write = storage_mips_write_only(res);
                        trace.indexed(ShadowCheck::StorageMipRead, resource, 0, ShadowOutcome::Exact(may_write), Some("storage_mips_read"));
                        let span_fits = storage_mips_span_fits(&t);
                        trace.indexed(ShadowCheck::StorageMipSpan, resource, 0,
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
                                        survey_image::<OBSERVE>(cx, at, &tw, false, true, uses, None, out, evidence.as_deref_mut());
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
        let carried = carried.into_inner();
        for &(_, why) in &carried {
            out.push(Reason::own(why));
        }
        note_carried(&mut cx.unrun, false, carried, &[]);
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
                        let v = if res.scalar { Vsharp::decode(&w) } else { Vsharp::decode_bound(&w) };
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
                    survey_image::<OBSERVE>(cx, at, &w, res.written, res.read, uses, slot.map(|s| s.spec), out, evidence.as_deref_mut());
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
                                        survey_image::<OBSERVE>(cx, at, &tw, false, true, uses, None, out, evidence.as_deref_mut());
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

    /// Partition the base that would reach the production Arena::locate,
    /// conditional on decoding the missing command-entry pointer. No probe
    /// records or uses a speculative binding. The guard separates these
    /// branch visits from the command's exact lookup.
    #[allow(clippy::too_many_arguments)]
    fn observe_global_placement<'plan, const OBSERVE: bool>(
        &self, guest: &super::super::guest::GuestReader<'_, OBSERVE>,
        recorded: &super::super::ranges::RecordedBindings<'plan>, plan: &Plan,
        res: &'plan rdna::analysis::Resource, regs: &Regs, user: &[u32], code_base: u64,
        table_bytes: Option<Option<u64>>, addressed: bool, at: At, resource: u64,
        scope: &mut super::super::issue::allwhy::what_if::Scope,
    ) -> Result<String, &'static str> {
        use super::super::{guest::Addr, ranges::{GUEST_END, guest_range}};
        use rdna::analysis::{Prov, Ptr};

        let (ptr, bias) = match res.dwords.as_slice() {
            [Prov::PtrLo(lo, b), Prov::PtrHi(hi, c)] if lo == hi && b == c => (lo.clone(), u64::from(*b)),
            [Prov::Mem(lo, a), Prov::Mem(hi, b)] if lo == hi && a.wrapping_add(4) == *b =>
                (Ptr::Mem(Box::new(lo.clone()), *a), 0),
            _ => return Err("global_range_needs_command_entry_pointer_dwords"),
        };
        let halves = pointer_words(guest, regs, user, code_base, &ptr)?;
        let runs = guest.arena.device_runs().ok_or("global_lookup_needs_arena_run_table")?;
        let len = table_bytes.unwrap_or_else(|| super::global_extent(res));
        let align = if res.scalar || table_bytes.is_some() { 4 } else { 1 };
        let max_len = if addressed { u64::from(u32::MAX) } else { self.gpu.max_range().min(u64::from(u32::MAX)) };
        if len.is_some_and(|len| len == 0 || len > max_len) {
            return Err("global_pointer_no_feasible_span_reaches_guest_lookup");
        }
        let mut cuts = vec![0, GUEST_END];
        // GpuArena::device_runs lists exactly the pieces GpuArena::locate
        // (FrameSpace::place_read) can place. Keep touching pieces separate:
        // a range crossing their backing boundary is still a gap.
        for run in runs.runs.iter() {
            if run.start >= GUEST_END || run.start >= run.end {
                continue;
            }
            let end = run.end.min(GUEST_END);
            cuts.extend([run.start, end]);
            if let Some(len) = len.filter(|&len| len != 0) {
                if let Some(last) = end.checked_sub(len).filter(|&last| last >= run.start) {
                    cuts.push(last + 1);
                }
            }
        }
        if let Some(len) = len.filter(|&len| len != 0) {
            cuts.push(GUEST_END - len + 1);
        }
        if table_bytes.is_none() {
            for candidate in &plan.resources {
                if !matches!(candidate.kind, ResKind::Buffer | ResKind::ImageTable)
                    || res.dwords.iter().any(|half| matches!(half,
                        Prov::PtrLo(Ptr::Buffer(source, _), _) | Prov::PtrHi(Ptr::Buffer(source, _), _)
                        if source.as_slice() == candidate.dwords.as_slice()))
                {
                    continue;
                }
                let Ok(words) = <&[Prov; 4]>::try_from(candidate.dwords.as_slice()) else { continue };
                if !words.iter().all(|p| prov_registers_proved(p, regs)) {
                    return Err("global_lookup_needs_command_entry_target_descriptor_sgprs");
                }
                // An unresolved declaration can clip the shader extent,
                // supply its length, or make the target ambiguous. Omitting
                // it would prove a different input to native placement.
                let v = guest.binding_vsharp(words, user, code_base)
                    .map_err(|_| "global_lookup_needs_command_entry_target_descriptor_dwords")?;
                // Only cuts are needed here. RecordedBindings::target itself
                // decides which declarations apply, including ambiguous ones.
                // These two spans include every possible native declaration.
                let scalar = super::super::ranges::scalar_span(&v);
                for (start, size) in [(scalar.base, Some(scalar.len)), (v.base, v.isa_bytes())] {
                    let Some(span) = size.and_then(|size| guest_range(start, size).ok()) else { continue };
                    let end = span.base + span.len;
                    cuts.extend([span.base, end]);
                    if let Some(len) = len.filter(|&len| len != 0) {
                        if let Some(last) = end.checked_sub(len).filter(|&last| last >= start) {
                            cuts.push(last + 1);
                        }
                    } else {
                        // Without shader extent the length is end - base.
                        cuts.push(end.saturating_sub(max_len));
                    }
                }
            }
        }
        cuts.sort_unstable();
        cuts.dedup();

        let mut representatives = [None; 2];
        for cell in cuts.windows(2) {
            let Some(base) = global_cell_base([cell[0], cell[1]], halves, bias, align) else { continue };
            let declared = if table_bytes.is_none() {
                recorded.target(guest, &res.dwords, user, code_base, base).and_then(|view| view.remaining(base))
            } else {
                None
            };
            let Some(len) = len.or(declared) else { continue };
            if len == 0 || len > max_len || declared.is_some_and(|remaining| len > remaining) {
                continue;
            }
            let Ok(range) = guest_range(base, len) else { continue };
            let mapped = guest.arena.locate(range).is_ok();
            representatives[usize::from(mapped)].get_or_insert(range);
            if representatives.iter().all(Option::is_some) {
                break;
            }
        }
        if representatives.iter().all(Option::is_none) {
            return Err("global_pointer_no_feasible_span_reaches_guest_lookup");
        }
        // Between the cuts, an eligible start stays in the same arena piece
        // or gap. Its end either moves with the start (fixed length, cut at
        // each piece's last fitting start) or is the fixed declaration end.
        // Thus there can be no further lookup outcome in an unvisited cell
        // once both outcomes have a feasible representative.
        scope.guarded(at, "global_pointer_over_command_entry_addresses", |scope| {
            let mut trace = ShadowTrace::<true>::new(Some(scope), at);
            for range in representatives.into_iter().flatten() {
                let _ = self.place_with::<true>(guest.arena, range, !addressed, Some((&mut trace, resource, true, None)), (), ());
            }
        });
        if halves.iter().all(Option::is_some) {
            return Ok(String::new());
        }
        let input = match pointer_slot(guest, regs, user, code_base, &ptr)? {
            Some(slot) => halves.into_iter().enumerate().filter(|(_, half)| half.is_none())
                .map(|(idx, _)| format!("dword@{:#x}", slot + 4 * idx as u64)).collect::<Vec<_>>().join(","),
            None => match recorded.pointer(guest, &res.dwords, user, code_base) {
                Ok((Addr::Gpu(chain), _)) => format!(
                    "GPU_resident_command_entry_pointer_chain@{:#x}:{:?} (8 bytes per Deref64)", chain.base, chain.ops),
                _ => format!("command_entry_pointer:{ptr:?}"),
            },
        };
        Ok(input)
    }
}

/// Pick an attainable aligned start in a half-open address class. The
/// native pointer decoder accepts unsigned 48-bit and canonical high
/// encodings. With neither high word held, the unsigned form alone reaches
/// every address. The low word, if held, fixes the residue modulo 2^32.
fn global_cell_base([start, end]: [u64; 2], [lo, hi]: [Option<u32>; 2], bias: u64, align: u64) -> Option<u64> {
    use super::super::ranges::GUEST_END;
    let aligned = |n: u64| n.div_ceil(align) * align;
    let start = aligned(start).max(bias) - bias;
    let end = aligned(end).checked_sub(bias)?;
    let (start, end) = match hi {
        Some(hi) => {
            let (decoded, _) = super::super::guest::pointer_form(u64::from(hi) << 32).ok()?;
            (start.max(decoded), end.min(decoded + (1 << 32)))
        }
        None => (start, end),
    };
    let raw = match lo {
        Some(lo) => start + u64::from(lo.wrapping_sub(start as u32)),
        None => start,
    };
    (raw < end && raw + bias < GUEST_END).then_some((raw + bias) & !(align - 1))
}

fn only_buffer_records_unseen(unseen: u8, resource: &rdna::analysis::Resource) -> bool {
    unseen == 1 << 2 && resource.dwords.len() == 4
        && matches!(resource.dwords[2], rdna::analysis::Prov::Unknown | rdna::analysis::Prov::User(_))
        && [0, 1, 3].into_iter().all(|i| resource.dwords[i] != resource.dwords[2])
}

/// Read each command-entry pointer dword independently. A missing half must
/// not hide the half replay still holds (RDNA2 ISA §7.2.1, S_LOAD_DWORDX2
/// and S_BUFFER_LOAD_DWORDX2). GuestReader applies the normal save version,
/// forwarded-copy and unrun-writer rules to both reads.
fn pointer_words<const OBSERVE: bool>(
    guest: &super::super::guest::GuestReader<'_, OBSERVE>, regs: &Regs, user: &[u32], code_base: u64,
    ptr: &rdna::analysis::Ptr,
) -> Result<[Option<u32>; 2], &'static str> {
    use rdna::analysis::Ptr;
    if let Ptr::User(index) = ptr {
        return Ok(std::array::from_fn(|half| {
            let index = usize::from(*index) + half;
            user.get(index).copied().filter(|_| regs.proven_addr(sh_address(REG_USER_DATA + index as u32)))
        }));
    }
    if !ptr_registers_proved(ptr, regs) {
        return Ok([None; 2]);
    }
    if let Ptr::Pc(_) = ptr {
        return Ok(guest.ptr(ptr, user, code_base).ok().map_or([None; 2], |raw| {
            [Some(raw as u32), Some((raw >> 32) as u32)]
        }));
    }
    let slot = pointer_slot(guest, regs, user, code_base, ptr)?;
    Ok(std::array::from_fn(|half| slot.and_then(|slot| guest.word(slot + half as u64 * 4).ok())))
}

fn pointer_slot<const OBSERVE: bool>(
    guest: &super::super::guest::GuestReader<'_, OBSERVE>, regs: &Regs, user: &[u32], code_base: u64,
    ptr: &rdna::analysis::Ptr,
) -> Result<Option<u64>, &'static str> {
    use rdna::analysis::Ptr;
    if !ptr_registers_proved(ptr, regs) {
        return Ok(None);
    }
    match ptr {
        Ptr::Mem(parent, offset) => match guest.ptr_addr(parent, user, code_base) {
            Ok(base) => Ok(Some(base + u64::from(*offset))),
            Err(why) if why.verdict == refusal::IMAGE_TABLE_EXTENT => {
                // Preserve a proved scalar slot refusal through a nested load.
                pointer_slot(guest, regs, user, code_base, parent)?;
                Ok(None)
            }
            Err(_) => Ok(None),
        },
        // A V# whose declared span passes the guest space is bounded by the slot's own reach (offset + 8), as the walk's `ptr_with_use` does.
        Ptr::Buffer(words, offset) => match guest.scalar_binding_reaching(words, user, code_base, u64::from(*offset) + 8) {
            Ok(range) => guest.pointer_slot(range, *offset).map(Some).map_err(|why| why.verdict),
            Err(_) => Ok(None),
        },
        Ptr::User(_) | Ptr::Pc(_) => Ok(None),
    }
}

#[derive(Clone, Copy)]
struct HeldBits {
    mask: u32,
    bits: u32,
    low: u32,
    high: u32,
}

impl Default for HeldBits {
    fn default() -> Self {
        Self { mask: 0, bits: 0, low: 0, high: u32::MAX }
    }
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

    /// Smallest word at or above the bound that satisfies the fixed bits.
    fn ceiling(mask: u32, bits: u32, lower: u32) -> Option<u32> {
        let candidate = (lower & !mask) | bits;
        if candidate == lower {
            return Some(lower);
        }
        // A smaller candidate must raise the lowest free zero above the
        // first fixed difference. A larger one already has its lowest pivot.
        let differing = 1 << (31 - (candidate ^ lower).leading_zeros());
        let pivot = if candidate > lower {
            differing
        } else {
            let free_zero = !(lower | mask | (differing - 1) | differing);
            if free_zero == 0 {
                return None;
            }
            1 << free_zero.trailing_zeros()
        };
        Some(((candidate | pivot) & !(pivot - 1)) | (bits & (pivot - 1)))
    }

    fn first(self, minimum: u32) -> Option<u32> {
        Self::ceiling(self.mask, self.bits, self.low.max(minimum)).filter(|&word| word <= self.high)
    }

    fn last(self) -> Option<u32> {
        Self::ceiling(self.mask, !self.bits & self.mask, !self.high).map(|word| !word).filter(|&word| word >= self.low)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ByteOrigin<'a> {
    User,
    Guest,
    Relative(&'a rdna::analysis::Ptr, [Option<u32>; 2]),
    Pc(u64),
    Binding(&'a [rdna::analysis::Prov; 4]),
    Independent(u8),
}

#[derive(Clone, Copy)]
struct DwordInput<'a> {
    origin: ByteOrigin<'a>,
    offset: u64,
    saved: Option<u32>,
}

impl<'a> DwordInput<'a> {
    fn new(origin: ByteOrigin<'a>, offset: u64) -> Self {
        Self { origin, offset, saved: None }
    }
}

fn buffer_memory_input<'a, const OBSERVE: bool>(
    guest: &super::super::guest::GuestReader<'_, OBSERVE>, regs: &Regs, user: &[u32], code_base: u64,
    ptr: &'a rdna::analysis::Ptr, offset: u32,
) -> Result<DwordInput<'a>, &'static str> {
    let offset = u64::from(offset);
    let known = ptr_registers_proved(ptr, regs).then(|| guest.ptr_addr(ptr, user, code_base).ok()).flatten();
    Ok(match known {
        Some(base) => DwordInput::new(ByteOrigin::Guest, base + offset),
        None => DwordInput::new(ByteOrigin::Relative(ptr, pointer_words(guest, regs, user, code_base, ptr)?), offset),
    })
}

fn buffer_pointer_input<'a, const OBSERVE: bool>(
    guest: &super::super::guest::GuestReader<'_, OBSERVE>, regs: &Regs, user: &[u32], code_base: u64,
    ptr: &'a rdna::analysis::Ptr,
) -> Result<[DwordInput<'a>; 2], &'static str> {
    use rdna::analysis::Ptr;
    let base = match ptr {
        Ptr::User(i) => DwordInput::new(ByteOrigin::User, 4 * u64::from(*i)),
        // This is an immediate address, not a load at that address.
        Ptr::Pc(offset) => DwordInput::new(ByteOrigin::Pc(*offset), 0),
        Ptr::Mem(parent, offset) => buffer_memory_input(guest, regs, user, code_base, parent, *offset)?,
        Ptr::Buffer(words, offset) => pointer_slot(guest, regs, user, code_base, ptr)?
            .map_or(DwordInput::new(ByteOrigin::Binding(words), u64::from(*offset)),
                |slot| DwordInput::new(ByteOrigin::Guest, slot)),
    };
    let saved = pointer_words(guest, regs, user, code_base, ptr)?;
    Ok(std::array::from_fn(|i| DwordInput { offset: base.offset + 4 * i as u64, saved: saved[i], ..base }))
}

#[derive(Clone, Copy)]
enum BufferInput<'a> {
    Word(DwordInput<'a>),
    Add { halves: [DwordInput<'a>; 2], bias: u32, high: bool },
}

#[derive(Clone, Copy)]
struct ByteSet([u64; 4]);

impl ByteSet {
    const ALL: Self = Self([u64::MAX; 4]);

    fn is_empty(self) -> bool {
        self.0 == [0; 4]
    }

    fn intersect(self, other: Self) -> Self {
        Self(std::array::from_fn(|i| self.0[i] & other.0[i]))
    }

    fn masked(mask: u8, bits: u8) -> Self {
        const LO: [u64; 6] = [0xaaaa_aaaa_aaaa_aaaa, 0xcccc_cccc_cccc_cccc,
            0xf0f0_f0f0_f0f0_f0f0, 0xff00_ff00_ff00_ff00, 0xffff_0000_ffff_0000, 0xffff_ffff_0000_0000];
        let mut word = u64::MAX;
        for (i, ones) in LO.into_iter().enumerate() {
            if mask & (1 << i) != 0 {
                word &= if bits & (1 << i) != 0 { ones } else { !ones };
            }
        }
        Self(std::array::from_fn(|i| if ((i as u8 * 64) ^ bits) & mask & 192 == 0 { word } else { 0 }))
    }

    fn below(limit: u16) -> Self {
        Self(std::array::from_fn(|i| {
            let n = limit.saturating_sub(i as u16 * 64);
            match n {
                0 => 0,
                1..=63 => (1 << n) - 1,
                _ => u64::MAX,
            }
        }))
    }

    fn source(mask: u8, bits: u8, add: u16, carry: bool) -> Self {
        let result = Self::masked(mask, bits).0;
        let shift = u32::from(add % 64);
        let chunk = usize::from(add / 64);
        let no_carry = Self::below(256 - add).0;
        Self(std::array::from_fn(|i| {
            let word = (i + chunk) & 3;
            let shifted = if shift == 0 { result[word] } else {
                result[word] >> shift | result[(word + 1) & 3] << (64 - shift)
            };
            shifted & if carry { !no_carry[i] } else { no_carry[i] }
        }))
    }

    fn first(self) -> u8 {
        let i = self.0.iter().position(|&w| w != 0).expect("feasible byte");
        (64 * i + self.0[i].trailing_zeros() as usize) as u8
    }

    fn last(self) -> u8 {
        let i = self.0.iter().rposition(|&w| w != 0).expect("feasible byte");
        (64 * i + 63 - self.0[i].leading_zeros() as usize) as u8
    }

    fn without_first(self) -> Self {
        let mut next = self;
        let word = next.0.iter_mut().find(|w| **w != 0).expect("feasible byte");
        *word &= *word - 1;
        next
    }
}

#[derive(Clone, Copy, Default)]
struct ByteStep {
    raw: usize,
    bias: u8,
    first: bool,
    output: Option<(usize, usize)>,
}

#[derive(Clone, Copy, Default)]
struct ByteResult {
    raw: usize,
    add: u8,
}

#[derive(Clone, Copy)]
struct AddressDomain {
    first: i64,
    last: i64,
    step: i64,
    residue: i64,
}

impl AddressDomain {
    const LAST: i64 = super::super::ranges::GUEST_END as i64 - 1;
    const GUEST: Self = Self { first: 0, last: Self::LAST, step: 1, residue: 0 };
    const ABSOLUTE: Self = Self { last: 0, ..Self::GUEST };

    fn for_origin(origin: ByteOrigin<'_>) -> Self {
        match origin {
            ByteOrigin::Relative(_, [lo, hi]) => {
                let (first, last) = match hi {
                    Some(hi) => match super::super::guest::pointer_form(u64::from(hi) << 32) {
                        Ok((start, _)) => (start as i64, start as i64 + (1 << 32) - 1),
                        Err(_) => return Self { last: -1, ..Self::GUEST },
                    },
                    None => (0, Self::LAST),
                };
                let (step, residue) = lo.map_or((1, 0), |lo| (1 << 32, i64::from(lo)));
                Self { first, last, step, residue }
            }
            ByteOrigin::Binding(_) => Self { step: 4, ..Self::GUEST },
            _ => unreachable!("only guest address roots have address domains"),
        }
    }

    /// Intersect this root with another root plus its displacement.
    fn constrain(&mut self, other: Self, delta: i64) -> bool {
        self.first = self.first.max(other.first - delta);
        self.last = self.last.min(other.last - delta);
        let residue = (other.residue - delta).rem_euclid(other.step);
        if (self.residue - residue).rem_euclid(self.step.min(other.step)) != 0 {
            return false;
        }
        if self.step < other.step {
            self.step = other.step;
            self.residue = residue;
        }
        self.first += (self.residue - self.first).rem_euclid(self.step);
        self.first <= self.last
    }
}

struct BufferBytes {
    steps: Vec<ByteStep>,
    held: [ByteSet; 32],
    independent_words: bool,
    addresses: Vec<(usize, i64, usize)>,
    address_domains: Vec<AddressDomain>,
}

impl BufferBytes {
    fn new(words: [BufferInput<'_>; 4], sources: [u8; 4]) -> Self {
        let mut keys = Vec::with_capacity(32);
        let mut steps = Vec::with_capacity(32);
        let mut held = [ByteSet::ALL; 32];
        let mut independent_words = true;
        for (word, input) in words.into_iter().enumerate() {
            if usize::from(sources[word]) != word {
                continue;
            }
            let (inputs, add, high) = match input {
                BufferInput::Word(input) => ([Some(input), None], 0, false),
                BufferInput::Add { halves, bias, high } => {
                    independent_words = false;
                    ([Some(halves[0]), high.then_some(halves[1])], bias, high)
                }
            };
            for (half, input) in inputs.into_iter().enumerate() {
                let Some(input) = input else { continue };
                for byte in 0..4 {
                    let key = (input.origin, input.offset + byte as u64);
                    let raw = if let Some(prior) = keys.iter().position(|&known| known == key) {
                        independent_words = false;
                        prior
                    } else {
                        keys.push(key);
                        keys.len() - 1
                    };
                    if let Some(value) = input.saved {
                        held[raw] = held[raw].intersect(ByteSet::masked(255, value.to_le_bytes()[byte]));
                    }
                    let output = (half == usize::from(high)).then_some((word, byte));
                    steps.push(ByteStep {
                        raw, bias: if half == 0 { add.to_le_bytes()[byte] } else { 0 },
                        first: half == 0 && byte == 0, output,
                    });
                }
            }
        }
        let mut roots = vec![ByteOrigin::Guest];
        let mut address_domains = vec![AddressDomain::ABSOLUTE];
        let mut addresses = Vec::new();
        for (raw, &(origin, offset)) in keys.iter().enumerate() {
            if matches!(origin, ByteOrigin::Guest | ByteOrigin::Relative(..) | ByteOrigin::Binding(_)) {
                let root = roots.iter().position(|&other| other == origin).unwrap_or_else(|| {
                    roots.push(origin);
                    address_domains.push(AddressDomain::for_origin(origin));
                    roots.len() - 1
                });
                let offset = offset as i64;
                address_domains[root].last = address_domains[root].last.min(AddressDomain::LAST - offset);
                addresses.push((root, offset, raw));
            }
        }
        Self { steps, held, independent_words, addresses, address_domains }
    }

    fn visit(
        &self, fields: [HeldBits; 4], sources: [u8; 4], count_matters: bool,
        mut visit: impl FnMut([u32; 4]) -> bool,
    ) -> bool {
        if self.held.iter().any(|set| set.is_empty()) {
            return false;
        }
        let mut held = self.held;
        self.carry_classes(0, false, &fields, &mut held, &mut [[ByteResult::default(); 4]; 4],
            &mut |raw, outputs| {
                byte_representatives(raw, outputs, sources, count_matters, &mut visit)
            })
    }

    fn carry_classes(
        &self, step: usize, carry: bool, fields: &[HeldBits; 4],
        raw: &mut [ByteSet; 32], outputs: &mut [[ByteResult; 4]; 4],
        visit: &mut impl FnMut(&[ByteSet; 32], &[[ByteResult; 4]; 4]) -> bool,
    ) -> bool {
        let Some(step_info) = self.steps.get(step) else { return visit(raw, outputs) };
        let add = u16::from(step_info.bias) + u16::from(carry && !step_info.first);
        let (mask, bits) = match step_info.output {
            Some((word, byte)) => {
                outputs[word][byte] = ByteResult { raw: step_info.raw, add: add as u8 };
                (fields[word].mask.to_le_bytes()[byte], fields[word].bits.to_le_bytes()[byte])
            }
            None => (0, 0),
        };
        let previous = raw[step_info.raw];
        // Within a carry class, output and raw byte have a monotone
        // one-to-one relation. Intersect every use of that raw byte.
        for carry in [false, true] {
            if (add == 0 && carry) || (add == 256 && !carry) {
                continue;
            }
            let selected = previous.intersect(ByteSet::source(mask, bits, add, carry));
            if !selected.is_empty() {
                raw[step_info.raw] = selected;
                if self.carry_classes(step + 1, carry, fields, raw, outputs, visit) {
                    return true;
                }
            }
        }
        raw[step_info.raw] = previous;
        false
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct ByteAliases {
    root: [usize; 5],
    delta: [i64; 5],
}

impl ByteAliases {
    const SEPARATE: Self = Self { root: [0, 1, 2, 3, 4], delta: [0; 5] };

    fn join(mut self, a: (usize, i64), b: (usize, i64)) -> Option<Self> {
        let (a, b) = if self.root[a.0] <= self.root[b.0] { (a, b) } else { (b, a) };
        let stay = self.root[a.0];
        let move_root = self.root[b.0];
        if stay == move_root {
            return None;
        }
        let shift = self.delta[a.0] + a.1 - self.delta[b.0] - b.1;
        for (root, delta) in self.root.iter_mut().zip(&mut self.delta) {
            if *root == move_root {
                *root = stay;
                *delta += shift;
            }
        }
        Some(self)
    }

    fn domains(self, inputs: &[AddressDomain]) -> Option<[AddressDomain; 5]> {
        // At most one effective address root per V# word, plus the
        // absolute guest address root shared by all resolved reads.
        let mut roots = [AddressDomain::GUEST; 5];
        for (i, &input) in inputs.iter().enumerate() {
            if !roots[self.root[i]].constrain(input, self.delta[i]) {
                return None;
            }
        }
        Some(roots)
    }
}

/// The equalities forced by a joined class may also pin previously
/// independent groups. Keep only classes admitting distinct byte addresses
/// across groups. For every group, each cross-group byte pair forbids at
/// most one base given the other bases. The first N+1 possible bases thus
/// suffice for N such pairs: in any placement, one of them can replace
/// that group's base without creating any additional equalities.
fn group_placements_fit(
    domains: &[AddressDomain; 5], groups: &[usize], forbidden: &[(usize, usize, i64)],
    bases: &mut [Option<i64>; 5],
) -> bool {
    let Some((&group, rest)) = groups.split_first() else { return true };
    let domain = domains[group];
    let choices = 1 + forbidden.iter().filter(|&&(a, b, _)| a == group || b == group).count();
    (0..choices).any(|i| {
        let candidate = domain.first + i as i64 * domain.step;
        if candidate > domain.last || forbidden.iter().any(|&(a, b, shift)| {
            (a == group && bases[b] == Some(candidate + shift))
                || (b == group && bases[a] == Some(candidate - shift))
        }) {
            return false;
        }
        bases[group] = Some(candidate);
        let fits = group_placements_fit(domains, rest, forbidden, bases);
        bases[group] = None;
        fits
    })
}

impl BufferBytes {
    fn with_aliases(&self, aliases: ByteAliases) -> Self {
        let mut placed = Vec::with_capacity(self.addresses.len());
        let mut byte = std::array::from_fn::<_, 32, _>(|i| i);
        let mut held = self.held;
        for &(root, offset, raw) in &self.addresses {
            let key = (aliases.root[root], offset + aliases.delta[root]);
            if let Some((_, real)) = placed.iter().find(|&&(other, _)| other == key) {
                byte[raw] = *real;
                held[*real] = held[*real].intersect(held[raw]);
            } else {
                placed.push((key, raw));
            }
        }
        let steps = self.steps.iter().map(|step| ByteStep { raw: byte[step.raw], ..*step }).collect();
        Self { steps, held, independent_words: false, addresses: Vec::new(), address_domains: Vec::new() }
    }

    /// An alias can occur only at a displacement that equates a byte from
    /// each of two inputs. All equalities in a connected set follow from a
    /// spanning tree of such matches. Enumerate those joins, deduplicate
    /// the relative placements and solve each distinct byte map jointly
    /// with all carries. Which placement actually occurs requires the
    /// missing command-entry effective addresses, named in the evidence.
    fn visit_aliases(&self, mut visit: impl FnMut(Self) -> bool) {
        use std::collections::HashSet;
        let separate = ByteAliases::SEPARATE;
        let mut edges = Vec::new();
        for (i, &(a, x, _)) in self.addresses.iter().enumerate() {
            for &(b, y, _) in &self.addresses[..i] {
                if a != b {
                    edges.push(if a < b { (a, b, x - y) } else { (b, a, y - x) });
                }
            }
        }
        edges.sort_unstable();
        edges.dedup();
        let mut seen = HashSet::from([separate]);
        let mut work = vec![separate];
        while let Some(aliases) = work.pop() {
            for &(a, b, shift) in &edges {
                let Some(overlapping) = aliases.join((a, shift), (b, 0)) else { continue };
                let Some(domains) = overlapping.domains(&self.address_domains) else { continue };
                if !seen.insert(overlapping) {
                    continue;
                }
                let mut forbidden = Vec::new();
                for &(a, b, shift) in &edges {
                    let (left, right) = (overlapping.root[a], overlapping.root[b]);
                    if left != right {
                        forbidden.push((left, right, shift + overlapping.delta[a] - overlapping.delta[b]));
                    }
                }
                let mut groups: Vec<_> = (0..self.address_domains.len()).filter(|&i| overlapping.root[i] == i).collect();
                groups.sort_unstable_by_key(|&i| (domains[i].last - domains[i].first) / domains[i].step);
                if group_placements_fit(&domains, &groups, &forbidden, &mut [None; 5])
                    && visit(self.with_aliases(overlapping))
                {
                    return;
                }
                // A feasible equality can force another join. Keep
                // expanding even when the partial class is too broad.
                work.push(overlapping);
            }
        }
    }
}

/// At fixed carries and descriptor flags, all source bytes are independent
/// after intersection, and each output byte increases with its source byte.
/// For the only count-dependent decision, keep zero and the minimum and
/// maximum nonzero count. If zero is feasible, raising one of its source
/// bytes to the next value attains the minimum nonzero count. This also
/// holds if several output bytes use the same raw byte.
fn byte_representatives(
    raw: &[ByteSet; 32], outputs: &[[ByteResult; 4]; 4], sources: [u8; 4], count_matters: bool,
    visit: &mut impl FnMut([u32; 4]) -> bool,
) -> bool {
    let assemble = |word: usize, bytes: &[u8; 32]| u32::from_le_bytes(outputs[word].map(|term| bytes[term.raw].wrapping_add(term.add)));
    let count = usize::from(sources[2]);
    let words = |bytes: &[u8; 32]| sources.map(|source| assemble(usize::from(source), bytes));
    let min = raw.map(ByteSet::first);
    if visit(words(&min)) {
        return true;
    }
    if !count_matters {
        return false;
    }
    if assemble(count, &min) == 0 {
        let next = outputs[count].iter().filter_map(|term| {
            let values = raw[term.raw].without_first();
            if values.is_empty() {
                return None;
            }
            let mut next = min;
            next[term.raw] = values.first();
            Some(next)
        }).min_by_key(|bytes| assemble(count, bytes));
        if let Some(next) = next && visit(words(&next)) {
            return true;
        }
    }
    let max = raw.map(ByteSet::last);
    assemble(count, &min) != assemble(count, &max) && visit(words(&max))
}

/// Use the saved output words and exact command-entry pointer halves where
/// held. Equal effective byte addresses (including shifted overlaps) share
/// one input even when the producing expressions are different. A common
/// unresolved base still proves equality of equal relative offsets. The
/// carry network applies each bias to those same bytes, so different
/// thresholds never form an independent cross product. RDNA2 ISA Â§7.2.1,
/// Â§8.1.5, Table 37 and S_ADD_U32/S_ADDC_U32 define the inputs.
struct BufferPartitions {
    separated: ShadowDomain,
    overlapping: Option<ShadowDomain>,
    unknown_aliases: bool,
}

fn joint_buffer_range<'a>(
    words: &[u32; 8], unseen: u8, res: &'a rdna::analysis::Resource,
    mut pointer: impl FnMut(&'a rdna::analysis::Ptr) -> Result<[DwordInput<'a>; 2], &'static str>,
    mut memory: impl FnMut(&'a rdna::analysis::Ptr, u32) -> Result<DwordInput<'a>, &'static str>,
    mut accepts: impl FnMut(&Vsharp) -> bool,
) -> Result<BufferPartitions, &'static str> {
    use rdna::analysis::{Prov, Ptr};
    let dwords = <&[Prov; 4]>::try_from(res.dwords.as_slice()).map_err(|_| "buffer_descriptor_word_count_unproved")?;
    if dwords.iter().enumerate().any(|(i, p)| unseen & (1 << i) != 0 && matches!(p, Prov::Table(..))) {
        return Err("buffer_descriptor_needs_selected_table_dword");
    }
    let sources: [u8; 4] = std::array::from_fn(|i| {
        (0..i).find(|&j| dwords[i] == dwords[j] && !matches!(dwords[i], Prov::Unknown | Prov::Table(..)))
            .unwrap_or(i) as u8
    });
    let mut held = [HeldBits::default(); 4];
    let mut missing_program_address = false;
    let mut input = [BufferInput::Word(DwordInput::new(ByteOrigin::Independent(0), 0)); 4];
    for (i, (source, input)) in dwords.iter().zip(&mut input).enumerate() {
        *input = match source {
            Prov::User(index) => BufferInput::Word(DwordInput::new(ByteOrigin::User, 4 * u64::from(*index))),
            Prov::Mem(ptr, offset) => BufferInput::Word(memory(ptr, *offset)?),
            Prov::PtrLo(ptr, bias) | Prov::PtrHi(ptr, bias) => {
                let halves = pointer(ptr)?;
                // Different s_getpc_b64 sites share the same program base.
                // Without it, independent raw address values would invent
                // relationships among immediate PC-derived words.
                missing_program_address |= matches!(ptr, Ptr::Pc(_)) && halves.iter().any(|half| half.saved.is_none());
                BufferInput::Add { halves, bias: *bias, high: matches!(source, Prov::PtrHi(..)) }
            }
            _ => BufferInput::Word(DwordInput::new(ByteOrigin::Independent(i as u8), 0)),
        };
    }
    if missing_program_address {
        return Err("buffer_descriptor_needs_command_entry_program_address");
    }
    for (i, &source) in sources.iter().enumerate() {
        if unseen & (1 << i) == 0 && held[source as usize].hold(u32::MAX, words[i]).is_none() {
            return Err("buffer_descriptor_source_versions_disagree");
        }
    }
    let bytes = BufferBytes::new(input, sources);
    if ByteAliases::SEPARATE.domains(&bytes.address_domains).is_none() {
        return Err("buffer_descriptor_source_has_no_valid_guest_address");
    }
    let (pass, fail) = if bytes.independent_words {
        joint_range_outcomes(held, sources, &mut accepts)
    } else {
        correlated_range_outcomes(&bytes, held, sources, &mut accepts)
    };
    if !pass && !fail {
        return Err("buffer_descriptor_source_versions_disagree");
    }
    let domain = |pass, fail| ShadowDomain::BufferJointRange { known: !unseen & 15, sources, pass, fail };
    let may_alias = bytes.address_domains.len() > 2
        || (bytes.address_domains.len() > 1 && bytes.addresses.iter().any(|&(root, _, _)| root == 0));
    let mut unknown_aliases = false;
    let mut alias = (false, false);
    if may_alias {
        bytes.visit_aliases(|joined| {
            unknown_aliases = true;
            let (p, f) = correlated_range_outcomes(&joined, held, sources, &mut accepts);
            alias.0 |= p;
            alias.1 |= f;
            // Additional equalities only narrow the original byte sets.
            // The remaining overlap classes cannot add another outcome.
            alias == (pass, fail)
        });
    }
    Ok(BufferPartitions { separated: domain(pass, fail),
        overlapping: (alias.0 || alias.1).then(|| domain(alias.0, alias.1)), unknown_aliases })
}

fn correlated_range_outcomes(
    bytes: &BufferBytes, held: [HeldBits; 4], sources: [u8; 4], mut accepts: impl FnMut(&Vsharp) -> bool,
) -> (bool, bool) {
    let (mut pass, mut fail) = (false, false);
    joint_range_fields(held, sources, |fields, count_matters| {
        bytes.visit(fields, sources, count_matters, |words| {
            if accepts(&Vsharp::decode(&words)) { pass = true } else { fail = true }
            pass && fail
        })
    });
    (pass, fail)
}


fn joint_range_outcomes(
    held: [HeldBits; 4], sources: [u8; 4], mut accepts: impl FnMut(&Vsharp) -> bool,
) -> (bool, bool) {
    let w2 = usize::from(sources[2]);
    let (mut pass, mut fail) = (false, false);
    joint_range_fields(held, sources, |field, count_matters| {
        let mut candidate = field.map(|field| field.first(0));
        if candidate.iter().any(Option::is_none) {
            return false;
        }
        let count = field[w2];
        let first = candidate[w2];
        let mut probe = |count| {
            candidate[w2] = count;
            let words = sources.map(|source| candidate[usize::from(source)].expect("feasible word"));
            if accepts(&Vsharp::decode(&words)) { pass = true } else { fail = true }
            pass && fail
        };
        probe(first)
            || (count_matters && first == Some(0) && count.first(1).is_some_and(|n| probe(Some(n))))
            || (count_matters && count.last().is_some_and(|n| Some(n) != first && probe(Some(n))))
    });
    (pass, fail)
}

/// Fix the fields that can change whether buffer_range succeeds. For a
/// valid descriptor with a fixed swizzled select-3 stride, the only
/// count-dependent guard is monotone on nonzero NUM_RECORDS.
fn joint_range_fields(
    held: [HeldBits; 4], sources: [u8; 4],
    mut probe: impl FnMut([HeldBits; 4], bool) -> bool,
) {
    use crate::gpu::desc::V_UNMAPPED_WORD3;
    const TYPE: u32 = 3 << 30;
    const SWIZZLE: u32 = 1 << 31;
    const STRIDE: u32 = 0x3fff << 16;
    const ADD_TID: u32 = 1 << 23;
    const SELECT: u32 = 3 << 28;
    const INDEX_STRIDE: u32 = 3 << 21;
    let [_, w1, _, w3] = sources.map(usize::from);

    // First set bit partitions nonzero TYPE and reserved fields. Their
    // result is independent of every other bit, even if those bits alias.
    let bad = TYPE | V_UNMAPPED_WORD3;
    let mut prior = 0;
    for bit in (0..32).map(|i| 1 << i).filter(|bit| bad & bit != 0) {
        let mut field = held;
        if field[w3].hold(prior | bit, bit).is_some() && probe(field, false) {
            return;
        }
        prior |= bit;
    }

    // Other swizzled selects only need stride mod 4 for acceptance.
    for sw in [0, SWIZZLE] {
        for tid in [0, ADD_TID] {
            for select in 0..4 {
                let bounds = sw != 0 && select == 3;
                let index_mask = if bounds { INDEX_STRIDE } else { 0 };
                let index_classes = if bounds { 4 } else { 1 };
                for index_stride in 0..index_classes {
                    let mut flags = held;
                    if flags[w3].hold(bad | ADD_TID | SELECT | index_mask, tid | select << 28 | index_stride << 21).is_none()
                        || flags[w1].hold(SWIZZLE, sw).is_none()
                    {
                        continue;
                    }
                    if sw == 0 {
                        if probe(flags, false) { return; }
                        continue;
                    }
                    for residue in 0..4 {
                        let mut stride = flags;
                        if stride[w1].hold(3 << 16, residue << 16).is_none() {
                            continue;
                        }
                        if !bounds || residue != 0 {
                            if probe(stride, false) { return; }
                            continue;
                        }
                        // The non-multiple-of-four classes above refuse
                        // before bounds. Only legal select-3 strides need
                        // their full value and the NUM_RECORDS extrema.
                        let lo = (stride[w1].bits & STRIDE) >> 16;
                        let hi = ((stride[w1].bits | !stride[w1].mask) & STRIDE) >> 16;
                        for value in (lo..=hi).step_by(4) {
                            let mut field = stride;
                            if field[w1].hold(STRIDE, value << 16).is_some() && probe(field, true) {
                                return;
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
#[test]
fn pointer_partition_masked_interval_extremes_match_enumeration() {
    for mask in 0..32 {
        for bits in (0..32).filter(|bits| bits & !mask == 0) {
            for low in 0..32 {
                for high in low..32 {
                    let held = HeldBits { mask: mask | !31, bits, low, high };
                    let feasible = || (low..=high).filter(|word| word & held.mask == bits);
                    assert_eq!(held.first(0), feasible().next());
                    assert_eq!(held.first(1), feasible().find(|&word| word != 0));
                    assert_eq!(held.last(), feasible().next_back());
                }
            }
        }
    }
    let at_carry = HeldBits { mask: 1, bits: 1, low: u32::MAX - 3, high: u32::MAX };
    assert_eq!(at_carry.first(0), Some(u32::MAX - 2));
    assert_eq!(at_carry.last(), Some(u32::MAX));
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
    let sw = HeldBits { mask: 0xBFFF_0000, bits: 0x8004_0000, ..HeldBits::default() };
    let select3 = HeldBits { mask: u32::MAX, bits: 3 << 28, ..HeldBits::default() };
    let held = [HeldBits::default(), sw, HeldBits::default(), select3];
    assert_eq!(joint_range_outcomes(held, [0, 1, 1, 3], accepts), (true, false));
    // (An independent count no longer fails: a swizzled select 3 follows the ISA's rule alone and its range check is the access's own, covdesc2v2.)
    assert_eq!(joint_range_outcomes(held, [0, 1, 2, 3], accepts), (true, false));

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
                        let fields = [HeldBits { mask: u32::MAX, bits: u32::MAX, ..HeldBits::default() },
                            HeldBits { mask: !(3 << 16), bits: base, ..HeldBits::default() }, HeldBits { mask: !7, bits: 0, ..HeldBits::default() },
                            HeldBits { mask: u32::MAX, bits: word3, ..HeldBits::default() }];
                        assert_eq!(joint_range_outcomes(fields, [0, 1, 2, 3], accepts), expected);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
#[test]
fn global_address_classes_preserve_bias_carry_alignment_and_encoding() {
    // Brute force short cells around both ends of the guest address space,
    // including the transition between raw low words, signed high and zero
    // high encodings, and an invalid high word.
    use super::super::ranges::GUEST_END;
    for center in [0, 1 << 32, 1 << 47, GUEST_END] {
        let low = center.saturating_sub(12);
        let end = (center + 12).min(GUEST_END);
        let host_high = (center.saturating_sub(1) >> 32) as u32;
        for hi in [None, Some(host_high), Some(0xffff_0000 | host_high), Some(0xffff_8000), Some(0x10000)] {
            for lo in [None, Some(u32::MAX - 3), Some(0), Some(9)] {
                for align in [1, 4] {
                    for bias in [0, 1, 7] {
                        for boundary in low..end {
                            let cell = [boundary, (boundary + 5).min(end)];
                            let expected = (cell[0].saturating_sub(bias)..cell[1].saturating_add(align))
                                .filter(|&raw| raw + bias < GUEST_END)
                                .filter(|&raw| lo.is_none_or(|lo| raw as u32 == lo))
                                .filter(|&raw| hi.is_none_or(|hi| {
                                    super::super::guest::pointer_form(u64::from(hi) << 32 | u64::from(raw as u32))
                                        .is_ok_and(|(address, _)| address == raw)
                                }))
                                .map(|raw| (raw + bias) & !(align - 1))
                                .find(|base| (cell[0]..cell[1]).contains(base));
                            assert_eq!(global_cell_base(cell, [lo, hi], bias, align), expected, "{cell:?} {lo:?} {hi:?} {align} {bias}");
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
#[test]
fn joint_vsharp_compares_every_alias_shift_and_bias_carry_with_exact_words() {
    use rdna::analysis::{Prov, ResKind, Resource};
    let res = Resource { kind: ResKind::Buffer, dwords: vec![Prov::Unknown; 4],
        read: true, written: false, formatted: false, atomic: false, scalar: false,
        table: None, extent: None, proven_extent: Some(4), proven_index: 0, proven_voffset: 4, proven_soffset: 0 };
    let accepts = |v: &Vsharp| super::buffer_range(v, &res, true, false).is_ok();
    let held = |word| HeldBits { mask: u32::MAX, bits: word, ..HeldBits::default() };
    let user = |offset| DwordInput::new(ByteOrigin::User, offset);
    let addr = |offset| DwordInput::new(ByteOrigin::Guest, offset);
    let caller = [0, 1, 2, 3];
    let lo = HeldBits { mask: !15, bits: u32::MAX - 15, ..HeldBits::default() };
    let hi = DwordInput { saved: Some((3 << 28) - 1), ..addr(4) };
    let ptr = [addr(0), hi];
    // V# count and flags use distinct biases on the same pointer. Word 0
    // exposes the raw low word and constrains which joint carries are
    // possible. Compare every value in the held class, including wrap.
    for count_bias in [0u32, 1, 4, 8, 15, 256, 0x8000_0000, u32::MAX] {
        for flags_bias in [0u32, 1, 4, 8, 15, 256, 0x8000_0000, u32::MAX] {
            let stride = 0x8004_0000;
            let fields = [lo, held(stride), HeldBits::default(), HeldBits::default()];
            let bytes = BufferBytes::new([BufferInput::Word(ptr[0]), BufferInput::Word(user(4)),
                BufferInput::Add { halves: ptr, bias: count_bias, high: false },
                BufferInput::Add { halves: ptr, bias: flags_bias, high: true }], caller);
            let mut expect = (false, false);
            for low in lo.bits..=u32::MAX {
                let high = hi.saved.unwrap().wrapping_add(u32::from(low.overflowing_add(flags_bias).1));
                let pass = accepts(&Vsharp::decode(&[low, stride, low.wrapping_add(count_bias), high]));
                expect.0 |= pass;
                expect.1 |= !pass;
            }
            assert_eq!(correlated_range_outcomes(&bytes, fields, caller, accepts), expect,
                "count bias {count_bias:#x} / flags bias {flags_bias:#x}");
        }
    }

    // Resolve two syntactically different roots at every overlap shift
    // of a dword, plus disjoint controls. The held unaligned load fixes
    // all but at most one byte of the observed count/flags relationship.
    let a = rdna::analysis::Ptr::User(0);
    let b = rdna::analysis::Ptr::User(2);
    let source0 = DwordInput::new(ByteOrigin::Relative(&a, [None; 2]), 8);
    let source1 = DwordInput::new(ByteOrigin::Relative(&b, [None; 2]), 4);
    let bytes = BufferBytes::new([BufferInput::Word(user(0)), BufferInput::Word(user(4)),
        BufferInput::Word(source0), BufferInput::Word(source1)], caller);
    let mut offsets = Vec::new();
    bytes.visit_aliases(|class| {
        let count = &class.steps[8..12];
        let flags = &class.steps[12..16];
        let (c, f) = count.iter().enumerate().find_map(|(c, count)| {
            flags.iter().position(|flag| count.raw == flag.raw).map(|f| (c, f))
        }).expect("overlap class contains a shared byte");
        let shift = c as i32 - f as i32;
        for (i, word) in count.iter().enumerate() {
            for (j, flag) in flags.iter().enumerate() {
                assert_eq!(word.raw == flag.raw, i as i32 == shift + j as i32);
            }
        }
        offsets.push(shift);
        false
    });
    offsets.sort_unstable();
    assert_eq!(offsets, (-3..=3).collect::<Vec<_>>());
    assert!(bytes.steps[8..12].iter().all(|count| bytes.steps[12..16].iter().all(|flags| count.raw != flags.raw)));

    // With the low halves held, only the one exact overlapping shift can
    // occur. A different held high half eliminates it despite equal lows.
    let left = DwordInput::new(ByteOrigin::Relative(&a, [Some(16), Some(2)]), 8);
    for (right_high, expected) in [(None, 1), (Some(3), 0)] {
        let right = DwordInput::new(ByteOrigin::Relative(&b, [Some(20), right_high]), 4);
        let bytes = BufferBytes::new([BufferInput::Word(user(0)), BufferInput::Word(user(4)),
            BufferInput::Word(left), BufferInput::Word(right)], caller);
        let mut overlaps = 0;
        bytes.visit_aliases(|class| {
            overlaps += 1;
            assert!(class.steps[8..12].iter().zip(&class.steps[12..16]).all(|(a, b)| a.raw == b.raw));
            false
        });
        assert_eq!(overlaps, expected);
    }
}

#[cfg(test)]
#[test]
fn vsharp_pc_values_do_not_alias_their_instruction_addresses() {
    use rdna::analysis::{Prov, Ptr, ResKind, Resource};
    let res = Resource { kind: ResKind::Buffer,
        dwords: vec![Prov::Unknown, Prov::Const(0), Prov::PtrLo(Ptr::Pc(4), 0), Prov::PtrHi(Ptr::Pc(0), 0)],
        read: true, written: false, formatted: false, atomic: false, scalar: false, table: None,
        extent: None, proven_extent: Some(4), proven_index: 0, proven_voffset: 4, proven_soffset: 0 };
    let ptr = |p: &Ptr| {
        let Ptr::Pc(offset) = *p else { unreachable!() };
        let raw = (2u64 << 32) + offset;
        std::array::from_fn(|i| DwordInput {
            saved: Some((raw >> (32 * i)) as u32),
            ..DwordInput::new(ByteOrigin::Pc(offset), 4 * i as u64)
        })
    };
    let partition = joint_buffer_range(&[0, 0, 4, 2, 0, 0, 0, 0], 1, &res, |p| Ok(ptr(p)), |_, _| unreachable!(),
        |v| super::buffer_range(v, &res, true, false).is_ok()).unwrap();
    assert!(!partition.unknown_aliases);
    assert!(matches!(partition.separated, ShadowDomain::BufferJointRange { pass: true, fail: false, .. }));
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

pub(super) fn prov_registers_proved(prov: &rdna::analysis::Prov, regs: &Regs) -> bool {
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
        if let Some((name, _)) = program_use_refusal(regs, prog) {
            out.push(Reason::own(name));
        }
        // A partial last group (`Regs::tail`, set by `whole_launch` on the reader's canonical registers) runs only a program whose stored module takes
        // the partial-group word (`partial_tail_module_unmasked` otherwise), as `registers_refusal` decides at the dispatch.
        if let Some((name, _)) = dispatch_seal::partial_tail_program(&mut Evaluation::off(), &regs.tail, prog) {
            out.push(Reason::own(name));
        }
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
fn survey_image<const OBSERVE: bool>(cx: &Ctx<'_>, at: &At, w: &[u32; 8], written: bool, read: bool, uses: crate::gpu::native_frame::issue::seam::ImageUses, spec: Option<ResSpec>, out: &mut Vec<Reason>, mut evidence: Option<&mut allwhy::Evidence>) {
    // An unbound T# (FORMAT INVALID or in no AMD table) is bound as its zero stand-in image (`stagedecode::bound_image_words`, covdesc2t2 R3, R4): it reads no guest
    // byte and no writer of the frame owes it a byte, so it has nothing to survey. A form the stand-in does not model is refused by name where the dispatch binds it.
    if crate::gpu::native_frame::images::is_unbound(w) {
        return;
    }
    let replay = cx.unrun.is_replay();
    let run_all = cx.unrun.run_all();
    let t = Tsharp::decode(w);
    match image_spec(&t) {
        Err(n) => out.push(Reason::own(n)),
        Ok(want) => {
            if let Some(spec) = spec {
                // The replay report and the observer share the dispatcher's image class and depth rules.
                if !super::spec_fits(spec, want) {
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
        // (One rule for a draw's storage image and a dispatch's: a 3D UAV T# of a level above 0 spans the volume the store holds, covdesc2t5.)
        let bytes = crate::gpu::native_frame::images::texture_span(&*cx.images, w, written).ok();
        if let Some(r) = bytes.filter(|&r| cx.unrun.covers_memory(r)) {
            let roots = if OBSERVE { evidence.as_deref().expect("run-all evidence").overlapping_writers(r, false) } else { crate::gpu::native_frame::draw::image_roots(cx, t.base, bytes) };
            note_roots(cx, at, t.base, &roots, bytes);
            out.push(Reason::with(hole::READ_BEFORE_WRITE, true, roots));
        }
        let view = crate::gpu::native_frame::images::view_range(&t);
        let (lo, hi) = if written { (view.0, view.0) } else { uses.reach.levels(view.0, view.1, t.min_lod) };
        if read {
            let layers = crate::gpu::native_frame::images::texture_layers(w);
            if OBSERVE {
                cx.images.observe_image_reads(t.base, lo, hi, layers, evidence.expect("run-all evidence"));
            } else {
                if let Some((name, _, refused)) = cx.images.unproven_contents_why(t.base, lo, hi, layers) {
                    let roots = if refused { crate::gpu::native_frame::draw::image_roots(cx, t.base, bytes) } else { Vec::new() };
                    if refused {
                        note_roots(cx, at, t.base, &roots, bytes);
                    }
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

/// A refused image read of a dispatch hands the census what the draw path hands it: the commands that may have written the image and its
/// memory range (`live::note_image_roots`, as `draw::check_unrun_reads` does for a draw). Only a live call's (a replay's uses are its own
/// report): the census links the reader to its writer when the reader's refusal is booked on this thread. One thread-local store, on the
/// refusal path.
fn note_roots(cx: &Ctx<'_>, at: &At, base: u64, roots: &[u64], bytes: Option<GuestRange>) {
    if !cx.unrun.records_uses() {
        crate::gpu::native_frame::live::note_image_roots(*at, base, roots, bytes);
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

    /// A survey of a partial last group (covcomp3, `Regs::tail` on the reader's canonical registers) names a stored program made without the
    /// partial-group word, as the dispatch does; a program with the word, a whole launch and a program of one thread are not named.
    #[test]
    fn a_survey_of_a_partial_last_group_names_a_program_made_without_the_word() {
        use crate::gpu::native_frame::regs::PartialTail;
        let program = |masked: bool, local: [u32; 3]| CsProgram {
            object: ComputeObject {
                shader: Default::default(), set_layout: Default::default(), pipeline_layout: Default::default(), push: true, sgpr_pc: false,
                bindless: false, addresses: false, lod_stats: false, local_size: local,
            },
            bindings: Vec::new(),
            rsrc2: 0,
            rsrc1: 0,
            vgprs: Ok(rdna::vgprs::Extent { fixed: 0, relative: false }),
            uses: Ok(Default::default()),
            denorm32_left: false,
            partial_tail: masked,
        };
        let named = |tail: PartialTail, prog: &CsProgram| {
            let mut regs = Regs::new();
            regs.tail = tail;
            let mut out = Vec::new();
            observe_register_fields(&regs, Some(prog), 0, &mut out);
            out.iter().any(|r| r.name == refusal::PARTIAL_TAIL_MODULE_UNMASKED)
        };
        let counts = PartialTail { counts: [3, 0, 0], ..Default::default() };
        let device = PartialTail { indirect_dims: true, ..Default::default() };
        for tail in [counts, device] {
            assert!(named(tail, &program(false, [8, 4, 2])), "{tail:?}");
            assert!(!named(tail, &program(true, [8, 4, 2])), "{tail:?}");
            assert!(!named(tail, &program(false, [1, 1, 1])), "{tail:?}: a group of one thread has no partial group");
        }
        assert!(!named(PartialTail::default(), &program(false, [8, 4, 2])), "a launch of whole groups takes any program");
    }
}
