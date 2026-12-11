//! The replay's report of every reason a refused dispatch fails for on its own (`holes-<i>.txt`, `also:`). Report only: it
//! reads what `SeamCompute::run` decides with, each check by itself and not behind the first refusal, and records and
//! changes nothing. A check that needs an input a failed one left unknown is not run: the input is named
//! `unknown:<input>`. Reasons that depend on a command that did not run (or ran on unproven data) are cascade ones (`*`).

use super::*;
use crate::gpu::native_frame::issue::seam::{Reason, Reasons};

impl<C: allwhy::Census, P: PicturePolicy> SeamCompute<C, P> {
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
            let guest = Guest { arena: cx.io.arena, stale: &self.stale, unrun: cx.unrun.book(), blanket: true, log: None, sub: cx.io.arena.submission(at.queue, at.submit), lax: None };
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
        let guest = super::super::guest::GuestReader::<OBSERVE> { arena: cx.io.arena, stale: &self.stale, unrun: cx.unrun.book(), blanket: true, log: None, sub: cx.io.arena.submission(at.queue, at.submit), lax: None };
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
                    trace.native(ShadowCheck::BufferRange, resource, 0, ShadowOutcome::WifComp(domain), None);
                } else {
                    let partition = joint_buffer_range(&w, unseen, res, |ptr| {
                        pointer_words(&guest, regs, &user, code_base, ptr)
                    }, |v| super::buffer_range(v, res, addressed, wave64).is_ok());
                    match partition {
                        Ok(domain) => trace.native(ShadowCheck::BufferRange, resource, 0, ShadowOutcome::WifComp(domain), None),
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
                            } else {
                                trace.native_result(ShadowCheck::BufferRange, resource, 0, &range.as_ref().map_err(|err| err.verdict));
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
                        (WHAT_IF && descriptor_known && res.kind == ResKind::Global).then_some((&mut *trace, resource)));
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
) -> [Option<u32>; 2] {
    use rdna::analysis::Ptr;
    if let Ptr::User(index) = ptr {
        return std::array::from_fn(|half| {
            let index = usize::from(*index) + half;
            user.get(index).copied().filter(|_| regs.proven_addr(sh_address(REG_USER_DATA + index as u32)))
        });
    }
    if !ptr_registers_proved(ptr, regs) {
        return [None; 2];
    }
    let slot = match ptr {
        Ptr::Pc(_) => return guest.ptr(ptr, user, code_base).ok().map_or([None; 2], |raw| {
            [Some(raw as u32), Some((raw >> 32) as u32)]
        }),
        Ptr::Mem(parent, offset) => guest.ptr_addr(parent, user, code_base).ok().map(|base| base + u64::from(*offset)),
        Ptr::Buffer(words, offset) => guest.scalar_binding(words, user, code_base).ok()
            .and_then(|range| super::super::guest::GuestReader::<OBSERVE>::pointer_slot(range, *offset).ok()),
        Ptr::User(_) => unreachable!(),
    };
    std::array::from_fn(|half| slot.and_then(|slot| guest.word(slot + half as u64 * 4).ok()))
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

/// Partition raw V# words, preserving held words, source equality, and
/// low-dword carry from a common pointer expression. RDNA2 ISA §8.1.5
/// and Table 37 define the range inputs. Word 0 only matters when it
/// constrains a source also used by words 1..3.
fn joint_buffer_range(
    words: &[u32; 8], unseen: u8, res: &rdna::analysis::Resource,
    mut read_pointer: impl FnMut(&rdna::analysis::Ptr) -> [Option<u32>; 2],
    mut accepts: impl FnMut(&Vsharp) -> bool,
) -> Result<ShadowDomain, &'static str> {
    use rdna::analysis::{Prov, Ptr};
    let dwords = <&[Prov; 4]>::try_from(res.dwords.as_slice()).map_err(|_| "buffer_descriptor_word_count_unproved")?;
    let sources: [u8; 4] = std::array::from_fn(|i| {
        (0..i).find(|&j| dwords[i] == dwords[j] && !matches!(dwords[i], Prov::Unknown | Prov::Table(..)))
            .unwrap_or(i) as u8
    });
    let mut held = [HeldBits::default(); 4];
    for (i, &source) in sources.iter().enumerate() {
        if unseen & (1 << i) == 0 && held[source as usize].hold(u32::MAX, words[i]).is_none() {
            return Err("buffer_descriptor_source_versions_disagree");
        }
    }

    let mut derived = None;
    let mut memory = None;
    for i in 1..4 {
        if held[sources[i] as usize].mask == u32::MAX {
            continue;
        }
        match &dwords[i] {
            Prov::PtrLo(ptr, bias) | Prov::PtrHi(ptr, bias) => {
                if derived.is_some_and(|other| other != (ptr, *bias)) {
                    return Err("buffer_descriptor_needs_pointer_pairs_or_distinct_bias_correlation");
                }
                derived = Some((ptr, *bias));
            }
            Prov::Mem(ptr, offset) => {
                // Separate dword loads through the same base can vary
                // independently only when their byte intervals do not overlap.
                for (j, word) in dwords.iter().enumerate() {
                    if let Prov::Mem(other, other_offset) = word {
                        if (j != 0 || unseen & 1 == 0) && (ptr != other
                            || (offset != other_offset && offset.abs_diff(*other_offset) < 4))
                        {
                            return Err("buffer_descriptor_needs_scalar_load_bytes_or_alias_proof");
                        }
                    }
                }
                memory = Some(ptr);
            }
            Prov::Table(..) => return Err("buffer_descriptor_needs_selected_table_dword"),
            _ => {}
        }
    }

    let mut partitions = [None, None];
    if let Some((ptr, bias)) = derived {
        if memory.is_some() || dwords.iter().any(|word| match word {
            Prov::Mem(..) => true,
            Prov::User(index) => matches!(ptr, Ptr::User(first) if *index == *first || first.checked_add(1) == Some(*index)),
            Prov::PtrLo(other, other_bias) | Prov::PtrHi(other, other_bias) => other == ptr && *other_bias != bias,
            _ => false,
        }) {
            return Err("buffer_descriptor_needs_pointer_pairs_or_source_alias_proof");
        }
        let [raw_lo, raw_hi] = read_pointer(ptr);
        // For fixed bias B and unknown raw low L, L+B either gives a low
        // result in B..=MAX without carry or in 0..B-1 with carry. Every
        // low result in its interval is attainable. The high result is the
        // raw high plus that carry modulo 2^32 (S_ADD_U32/S_ADDC_U32).
        // When neither raw half is held, the addition is a bijection and
        // the two output halves can vary independently.
        let carry_partitions = match (raw_lo, raw_hi) {
            (Some(lo), hi) => {
                let (lo, carry) = lo.overflowing_add(bias);
                [Some((lo, lo, hi.map(|hi| hi.wrapping_add(u32::from(carry))))), None]
            }
            (None, Some(hi)) => [
                Some((bias, u32::MAX, Some(hi))),
                bias.checked_sub(1).map(|last| (0, last, Some(hi.wrapping_add(1)))),
            ],
            (None, None) => [Some((0, u32::MAX, None)), None],
        };
        for (class, operands) in carry_partitions.into_iter().enumerate() {
            let Some((low, high, hi)) = operands else { continue };
            let mut fields = held;
            let feasible = dwords.iter().zip(sources).all(|(word, source)| {
                let field = &mut fields[source as usize];
                match word {
                    Prov::PtrLo(root, b) if root == ptr && *b == bias => {
                        field.low = low;
                        field.high = high;
                        field.first(0).is_some()
                    }
                    Prov::PtrHi(root, b) if root == ptr && *b == bias => {
                        hi.is_none_or(|hi| field.hold(u32::MAX, hi).is_some())
                    }
                    _ => true,
                }
            });
            if feasible {
                partitions[class] = Some(fields);
            }
        }
    } else {
        partitions[0] = Some(held);
    }

    let (mut pass, mut fail) = (false, false);
    for partition in partitions.into_iter().flatten() {
        let (can_pass, can_fail) = joint_range_outcomes(partition, sources, &mut accepts);
        pass |= can_pass;
        fail |= can_fail;
        if pass && fail {
            break;
        }
    }
    if !pass && !fail {
        return Err("buffer_descriptor_source_versions_disagree");
    }
    Ok(ShadowDomain::BufferJointRange { known: !unseen & 15, sources, pass, fail })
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
        let mut first = [0; 4];
        for i in 0..4 {
            if usize::from(sources[i]) != i { continue; }
            let Some(min) = field[i].first(0) else { return false };
            first[i] = min;
        }
        first[w2] = count;
        let words = sources.map(|source| first[source as usize]);
        if accepts(&Vsharp::decode(&words)) { pass = true } else { fail = true }
        pass && fail
    };

    // First set bit partitions nonzero TYPE and reserved fields. Their
    // result is independent of every other bit, even if those bits alias.
    let bad = TYPE | V_UNMAPPED_WORD3;
    let mut prior = 0;
    for bit in (0..32).map(|i| 1 << i).filter(|bit| bad & bit != 0) {
        let mut field = held;
        if field[w3].hold(prior | bit, bit).is_some()
            && let Some(count) = field[w2].first(0)
            && probe(field, count)
        {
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
                        let count = field[w2];
                        let Some(first) = count.first(0) else { continue };
                        if probe(field, first) { return (true, true); }
                        if let Some(last) = count.last().filter(|&last| last != first) {
                            if first == 0 && let Some(nonzero) = count.first(1).filter(|&n| n != last)
                                && probe(field, nonzero)
                            {
                                return (true, true);
                            }
                            if probe(field, last) { return (true, true); }
                        }
                    }
                }
            }
        }
    }
    (pass, fail)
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
    let ptr = rdna::analysis::Ptr::Mem(Box::new(rdna::analysis::Ptr::User(0)), 8);
    let two_biases = Resource { dwords: vec![Prov::Const(0), Prov::Const(0),
        Prov::PtrLo(ptr.clone(), 4), Prov::PtrHi(ptr, 8)], ..res.clone() };
    assert_eq!(joint_buffer_range(&[0; 8], 12, &two_biases, |_| [None; 2], |_| panic!("unproved correlation")),
        Err("buffer_descriptor_needs_pointer_pairs_or_distinct_bias_correlation"));
    let accepts = |v: &Vsharp| super::buffer_range(v, &res, true, false).is_ok();
    // When a swizzled stride word also supplies NUM_RECORDS, the
    // SWIZZLE_ENABLE bit is a lower bound on the raw count. An independent
    // count of one would trigger a refusal, but cannot occur in that case.
    let sw = HeldBits { mask: 0xBFFF_0000, bits: 0x8004_0000, ..HeldBits::default() };
    let select3 = HeldBits { mask: u32::MAX, bits: 3 << 28, ..HeldBits::default() };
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
