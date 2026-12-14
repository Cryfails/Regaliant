//! The replay's report of every reason a refused draw fails for on its own (`holes-<i>.txt`, `also:`). Report only: it
//! reads what the lane decides with, through the same functions where there is one, and changes nothing the walk does.
//!
//! Each check runs by itself, not behind the first refusal. A check that needs an input a failed one left unknown (the
//! stages that did not prepare, targets that did not decode, a program the store does not hold) is not run: the input is
//! named `unknown:<input>` and nothing is guessed in its place. Reasons that depend on a command that did not run are
//! marked as cascade ones (`*`).

use super::*;
use crate::gpu::native_frame::issue::seam::{Reason, Reasons};

// A proof is attached while running the survey's native evaluator. A report-only
// outcome has no way to create this token.
mod native {
    use super::{DrawBranch, DrawGate, DrawRule};

    #[derive(Clone, Copy)]
    pub(in crate::gpu::native_frame) struct SurveyPredicate {
        rule: DrawRule,
        branch: DrawBranch,
    }

    impl SurveyPredicate {
        pub(super) fn from_branch(branch: DrawBranch) -> Self {
            let gate = match branch {
                DrawBranch::Accepted(gate) | DrawBranch::Refused(gate, _) => gate,
            };
            let rule = match gate {
                DrawGate::InstanceCount => super::COUNT_PROOF,
                DrawGate::IndirectBase => super::INDIRECT_BASE,
                DrawGate::RangeShape => super::RANGE_SHAPE,
                DrawGate::RangePlacement => super::RANGE_PLACED,
                DrawGate::BufferDescriptor => super::STAGE_BUFFER,
                DrawGate::EmptyBuffer => super::STAGE_EMPTY_BUFFER,
                DrawGate::ImageTableIndex => super::STAGE_TABLE_SELECTION,
                DrawGate::IndirectRecordSelection => super::INDIRECT_RECORDS,
                DrawGate::Production(_) => unreachable!("production check requires a catalogue rule"),
            };
            Self { rule, branch }
        }

        pub(super) fn production(rule: DrawRule, branch: DrawBranch) -> Self {
            Self { rule, branch }
        }

        pub(in crate::gpu::native_frame) fn branch(self) -> DrawBranch { self.branch }

        pub(in crate::gpu::native_frame) fn rule(self) -> DrawRule { self.rule }
    }
}

pub(in crate::gpu::native_frame) use native::SurveyPredicate;

fn capture_decision<T>(
    visit: Option<&mut DrawVisit<'_>>, part: u8, value: Option<u64>, decision: DrawDecision<T>,
) -> Result<T, &'static str> {
    if let Some(visit) = visit {
        let reason = decision.result.as_ref().err().copied();
        let check = SurveyPredicate::from_branch(decision.branch.expect("draw decision was observed"));
        if let Some(row) = sealed_row(check.rule().id()) {
            visit.survey_estimate(row, check.rule(), part, value, reason, decision.result.is_ok());
        } else {
            visit.survey(check, part, value, reason, None);
        }
    }
    decision.result
}

fn production<T>(
    visit: Option<&mut DrawVisit<'_>>, rule: DrawRule, part: u8, operand: Option<u64>,
    check: ProductionCheck<T>,
) -> T {
    if let Some(visit) = visit {
        let branch = check.branch.expect("production check was observed");
        let reason = match branch {
            DrawBranch::Accepted(_) => None,
            DrawBranch::Refused(_, reason) => Some(reason),
        };
        if let Some(row) = sealed_row(rule.id()) {
            visit.survey_estimate(row, rule, part, operand, reason, reason.is_none());
        } else {
            visit.survey(SurveyPredicate::production(rule, branch), part, operand, reason, None);
        }
    }
    check.value
}

fn production_selector(
    visit: &mut DrawVisit<'_>, rule: DrawRule, part: u8, operand: Option<u64>,
    route: &'static str, check: ProductionCheck<bool>,
) {
    let branch = check.branch.expect("production selector was observed");
    if let Some(row) = sealed_row(rule.id()) {
        visit.survey_estimate(row, rule, part, operand, Some(route), matches!(branch, DrawBranch::Accepted(_)));
    } else {
        visit.survey(SurveyPredicate::production(rule, branch), part, operand, None, Some(route));
    }
}

fn sealed_row(check: &str) -> Option<rdna::seal::RowKey<'static>> {
    use survey_seal::*;
    Some(match check {
        "draw.state.blend_equation" => BLEND_EQUATION,
        "draw.state.blend_offer" => BLEND_OFFER,
        "draw.state.pixel_execution" => PIXEL_EXECUTION,
        "draw.index.exact_device_binding" => INDEX_BINDING,
        "draw.index.indirect_backing_count" => INDEX_BACKING,
        "draw.range.shape" => RANGE_SHAPE,
        "draw.range.placement" => RANGE_PLACEMENT,
        "draw.range.saved_version" => RANGE_VERSION,
        "draw.stage.input_version" => STAGE_VERSION,
        "draw.program.stage_bindings" => PROGRAM_BINDINGS,
        "draw.program.mrt_classes" => PROGRAM_MRT,
        "draw.stage.buffer_descriptor" => BUFFER_DESCRIPTOR,
        "draw.stage.image_descriptor" => IMAGE_DESCRIPTOR,
        "draw.stage.table_descriptor" => TABLE_DESCRIPTOR,
        "draw.stage.sampler_descriptor" => SAMPLER_DESCRIPTOR,
        "draw.stage.instance_location" => INSTANCE_LOCATION,
        "draw.stage.pixel_invocation" => PIXEL_INVOCATION,
        "draw.program.sampler_view_use" => SAMPLER_USE,
        _ => return None,
    })
}

fn capture_mask(
    visit: &mut DrawVisit<'_>, rule: DrawRule, part: u8, word: Option<u32>, mask: u32,
    reason: Option<&'static str>,
) {
    if let Some(word) = word {
        let pass = clear_packet_bits(word, mask);
        visit.named(rule, part, Outcome::Exact(pass), Some(u64::from(word)), reason.unwrap_or(rule.reason()));
    } else {
        // A masked equality can distinguish only zero from a nonzero
        // masked result. Test zero and one of the bits the check reads.
        let set = 1 << mask.trailing_zeros();
        let mut probe = |class, word| {
            if let Some(mut evaluation) = visit.packet_field_evaluation(rule, part, "masked_word", class) {
                admit_packet_mask_clear(&mut evaluation, word, mask)
            } else {
                clear_packet_bits(word, mask)
            }
        };
        let clear = probe("bits_clear", 0);
        let set = probe("bits_set", set);
        visit.check(rule, part, if clear && !set { Outcome::MaskEqual { mask, expected: 0 } } else { Outcome::Unresolved("packet_mask_partition_changed") }, None);
    }
}

impl<C: allwhy::Census, P: PicturePolicy, W: allwhy::what_if::Policy> DrawLane<C, P, W> {
    /// Every reason the draw at `c` fails for on its own. `pair`: its stages when they prepared, else `prepare_err`: why not.
    /// `first`: the refusal the walk named.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn survey(&mut self, at: &At, c: &CommandCtx<'_>, cx: &mut Ctx<'_>, pair: Option<&StagePair>, prepare_err: Option<&'static str>, first: &'static str) -> Reasons {
        let mut found: Vec<Reason> = Vec::new();
        self.survey_into(at, c, cx, pair, prepare_err, &mut found);
        // What the plan's own checks found as taint (the save's holes on a range) is a reason here; nothing of it stays.
        if let Some(t) = cx.unrun.taint() {
            for r in &t.cur {
                found.push(Reason::with(r.kind.clone(), !r.roots.is_empty(), r.roots.clone()));
            }
        }
        cx.unrun.taint_discard();
        Reasons::of(first, found)
    }

    #[allow(clippy::too_many_arguments)]
    fn survey_into(&mut self, at: &At, c: &CommandCtx<'_>, cx: &mut Ctx<'_>, pair: Option<&StagePair>, prepare_err: Option<&'static str>, out: &mut Vec<Reason>) {
        let regs = c.regs;
        let replay = cx.unrun.is_replay();
        let indirect = matches!(c.opcode, op::DRAW_INDEX_INDIRECT | op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDIRECT | op::DRAW_INDIRECT_MULTI);
        if !draw_opcode_supported(c.opcode) {
            out.push(Reason::own(refusal::DRAW_OPCODE_UNSUPPORTED));
            return;
        }
        if c.predicated {
            out.push(Reason::own(refusal::DRAW_PREDICATED));
        }
        let shader = targets::ctx(regs, 0x2880C);
        let fixed_resolve = targets::cb_mode(regs) == targets::CB_MODE_RESOLVE;
        let pops = targets::pops_request(shader).and_then(|request| {
            if fixed_resolve { Ok(targets::PopsForm::Off) } else { request.resolve(|| self.dev.pixel_interlock()) }
        });
        if let Err(name) = pops {
            // Reasons::of also collapses this name when target decode reports it independently.
            out.push(Reason::own(name));
        }
        if fixed_resolve {
            match targets::decode_resolve(regs) {
                Ok(pair) => Self::survey_color(cx, regs, 0, 1, (0, 0, pair.source.width, pair.source.height), out),
                Err(why) => out.push(Reason::own(why)),
            }
            return;
        }
        // The packet: what the draw issues, with its ranges placed. A packet that does not plan leaves the ranges unknown.
        let mut issue: Option<Issue> = None;
        let mut ranges_unknown = false;
        match c.opcode {
            op::DRAW_INDEX_AUTO => match c.payload.first() {
                None => out.push(Reason::own(refusal::DRAW_OPCODE_UNSUPPORTED)),
                Some(&count) if zero_draw_count(count) => return,
                Some(&v) => issue = Some(Issue::Auto(v)),
            },
            op::DRAW_INDEX_OFFSET_2 | op::DRAW_INDEX_2 => match if c.opcode == op::DRAW_INDEX_2 { self.plan_index2::<false>(c, cx, None) } else { self.plan_offset::<false>(c, cx, None) } {
                Ok(Some(i)) => issue = Some(i),
                Ok(None) => return,
                Err(s) => {
                    out.push(Reason::own(s.name));
                    ranges_unknown = true;
                }
            },
            _ => match self.plan_indirect::<false>(c, cx, None) {
                Ok(Some(i)) => issue = Some(i),
                Ok(None) => return,
                Err(s) => {
                    out.push(Reason::own(s.name));
                    ranges_unknown = true;
                }
            },
        }
        if ranges_unknown && c.opcode != op::DRAW_INDEX_AUTO {
            out.push(Reason::unknown("draw_ranges"));
        }
        // The stages.
        let Some(pair) = pair else {
            if let Some(e) = prepare_err {
                out.push(Reason::own(e));
            }
            out.push(Reason::unknown("stages"));
            return;
        };
        let indexed = issue.as_ref().map_or(matches!(c.opcode, op::DRAW_INDEX_OFFSET_2 | op::DRAW_INDEX_2 | op::DRAW_INDEX_INDIRECT | op::DRAW_INDEX_INDIRECT_MULTI), Issue::indexed);
        let sel = ColorSelect::of(regs, pair.pixel.as_ref().map_or(0, |p| p.mrt_mask));

        // The start-instance form and the store's answer.
        // (The form the draw's run asks the store for: a direct draw of a stage that names a start-instance slot is the same
        // base-instance form, `instance_slot_for`.)
        let slot: Option<Option<u8>> = match instance_slot_for(indirect, pair) {
            Ok(s) => Some(s),
            Err(n) => {
                out.push(Reason::own(n));
                None
            }
        };
        if let Some(Issue::Indirect { start_loc, .. }) = &issue {
            if let Err(n) = indirect_slot(pair, *start_loc) {
                out.push(Reason::own(n));
            }
        }
        let program = match slot {
            None => {
                out.push(Reason::unknown("store_key"));
                None
            }
            Some(slot) => {
                let shared = match if slot.is_some() { pair.key_indirect } else { pair.key } {
                    Some(Err(name)) => {
                        out.push(Reason::own(name));
                        None
                    }
                    Some(Ok(key)) => Some(Some(key)),
                    None => Some(None),
                };
                match shared {
                    None => None,
                    Some(shared) => {
                        let rt = if slot.is_some() { pair.key_rt_indirect } else { pair.key_rt };
                        let key = GraphicsKey { vertex: pair.vertex.code_hash, pixel: pair.pixel.as_ref().map(|p| p.code_hash), instance_slot: slot, key: shared, rt };
                        match cx.shaders.graphics(&key) {
                            Ok(p) => Some(p),
                            Err(n) => {
                                out.push(Reason::own(n));
                                None
                            }
                        }
                    }
                }
            }
        };

        // An indirect draw's records.
        if let (true, Some(Issue::Indirect { args, index, count_word, .. })) = (replay, &issue) {
            if cx.unrun.covers(args.range) {
                out.push(Reason::with(refusal::INDIRECT_ARGS_UNRUN_WRITER, true, cx.unrun.roots_or_unknown(args.range)));
                out.push(Reason::unknown("indirect_args_words"));
            }
            // (No record word is read: the args job checks them on the device.)
            if let Some(p) = count_word.as_ref().filter(|p| cx.unrun.covers(p.range)) {
                out.push(Reason::with(refusal::INDIRECT_ARGS_UNRUN_WRITER, true, cx.unrun.roots_or_unknown(p.range)));
            }
            if let Some((_, p)) = index.as_ref().filter(|(_, p)| cx.unrun.covers(p.range)) {
                out.push(Reason::with(refusal::INDEX_UNRUN_WRITER, true, cx.unrun.roots_or_unknown(p.range)));
            }
        } else if ranges_unknown && indirect {
            out.push(Reason::unknown("indirect_args_words"));
        }

        // Targets and state.
        let decoded = match targets::decode(regs, sel) {
            Ok(t) => Some(t),
            Err(n) => {
                out.push(Reason::own(n));
                None
            }
        };
        let state = decoded.as_ref().and_then(|(t, f)| match state_of_any(regs, t, f, sel, indexed) {
            Ok(s) => Some(s),
            Err(n) => {
                out.push(Reason::own(n));
                None
            }
        });
        if decoded.is_none() {
            out.push(Reason::unknown("targets"));
        } else if state.is_none() {
            out.push(Reason::unknown("draw_state"));
        }
        if let Some(s) = &state {
            if s.scissors_empty() {
                // Nothing of it is inside the scissor: it draws no pixel, and nothing below applies.
                return;
            }
        }
        if let Some((tgt, _)) = &decoded {
            // The render area of a draw with no attachment against the device's limits (the draw's own check, `draw_checked`).
            if tgt.attachless.is_some_and(|(w, h)| !framebuffer_fits((w, h), self.dev.max_framebuffer())) {
                out.push(Reason::own(targets::refusal::ATTACHLESS_AREA_OVER_DEVICE));
            }
        }

        // The stage's items.
        let v_items = pair.vertex.items();
        let p_items = match &pair.pixel {
            Some(p) => p.items(),
            None => Ok(Vec::new()),
        };
        if let Err(n) = &v_items {
            out.push(Reason::own(*n));
        }
        if let Err(n) = &p_items {
            out.push(Reason::own(*n));
        }
        // The pixel stage of the draw (`targets::ps_draw_of`): none with EXEC_ON_NOOP clear and no consumer, else the order of the tests against
        // a program that writes memory, as the draw decides it.
        let early_and_late = crate::gpu::offer_modes::current().early_and_late;
        let ps = match (pair.pixel.as_ref(), &decoded) {
            (Some(p), Some((tgt, facts))) => match targets::ps_draw_of(regs, facts, tgt, p.writes_memory, early_and_late) {
                Ok(d) => Some(d),
                Err(n) => {
                    out.push(Reason::own(n));
                    None
                }
            },
            _ => None,
        };
        let no_stage = ps.is_some_and(|d| d.no_stage);
        let order = ps.map_or(targets::PsOrder::Unseen, |d| d.order);
        // The program against the draw.
        match &program {
            Some(program) => {
                if program.pixel.is_some() != pair.pixel.is_some() {
                    out.push(Reason::own(refusal::STORE_BINDINGS_DIFFER));
                }
                if let Ok(items) = &v_items {
                    if let Err(n) = check_program(program, GfxStage::Vertex, items) {
                        out.push(Reason::own(n));
                    }
                }
                if let (Some(p), false) = (pair.pixel.as_ref(), no_stage) {
                    if !stored_tests_match(program, targets::ctx(regs, 0x2880C), p.writes_memory == Some(true), early_and_late) {
                        out.push(Reason::own(targets::refusal::PS_SHADER_CONTROL_DIFFERS));
                    }
                    if let Ok(form) = pops {
                        if !stored_pops_match(program, form) {
                            out.push(Reason::own(targets::refusal::PS_SHADER_CONTROL_DIFFERS));
                        }
                        if let Err(name) = targets::pops_delivery(regs, program.pops_delivery_mask) {
                            out.push(Reason::own(name));
                        }
                    }
                }
                if let (Ok(items), false) = (&p_items, no_stage) {
                    if let Err(n) = check_program(program, GfxStage::Pixel, items) {
                        out.push(Reason::own(n));
                    }
                    if items.iter().any(|i| matches!(i, Item::StorageImage { .. })) {
                        let early = targets::ctx(regs, 0x2880C) & (1 << 12) != 0;
                        if early != program.ps_early_tests {
                            out.push(Reason::own(refusal::PS_EARLY_TESTS_DIFFER));
                        }
                        let dctl = targets::ctx(regs, 0x28800);
                        // (Over the planes the draw binds; a draw whose targets did not decode is judged as if both planes were bound.)
                        let may_reject = match &decoded {
                            Some((tgt, _)) => targets::tests_can_reject(dctl, tgt),
                            None => targets::tests_can_reject_of(dctl, true, true),
                        };
                        if !early && order == targets::PsOrder::Unseen && may_reject.any() {
                            out.push(Reason::own(refusal::PS_STORE_TEST_ORDER));
                        }
                    }
                }
                if let (Some(state), Some((tgt, _))) = (&state, &decoded) {
                    let bound: [Option<vk::Format>; 8] = std::array::from_fn(|i| tgt.colors[i].map(|c| c.format));
                    if let Err(r) = crate::gpu::native_pass::direct::store_client::check_mrt_classes(&program.mrt, &bound) {
                        out.push(Reason::own(r.name()));
                    }
                    let caps = self.dev.caps();
                    if let Err(n) = state.validate(caps, GraphicsShaders { vertex: program.vertex, geometry: program.geometry.unwrap_or_default(), fragment: program.pixel.unwrap_or_default() }) {
                        out.push(Reason::own(n));
                    }
                } else {
                    out.push(Reason::unknown("draw_state"));
                }
            }
            None => out.push(Reason::unknown("store_program")),
        }
        if let Ok(items) = &v_items {
            if items.iter().any(|i| matches!(i, Item::StorageImage { .. })) {
                out.push(Reason::own(refusal::STORAGE_IMAGE_VERTEX));
            }
        }

        // What each item resolves to: its buffer's place, its texture and sampler decode.
        let bindless = program.as_ref().is_none_or(|p| p.bindless);
        for (io, items) in [(Some(&pair.vertex), &v_items), (pair.pixel.as_ref(), &p_items)] {
            let (Some(io), Ok(items)) = (io, items) else { continue };
            for item in items {
                match *item {
                    Item::Buffer { res, .. } | Item::Address { res } | Item::Formatted { res } => match io.buffer(res) {
                        Err(n) => out.push(Reason::own(n)),
                        // (A range with no byte in it: read by address it is the zero page's, every lane out of range, RDNA2 ISA 8.1, Table 35;
                        // any other form binds the null descriptor where the device has one.)
                        Ok((r, ..)) if r.len == 0 && !matches!(*item, Item::Address { .. }) => {
                            if !self.dev.null_descriptors() {
                                out.push(Reason::own(refusal::BUFFER_EMPTY));
                            }
                        }
                        Ok((r, ..)) if r.len == 0 => {}
                        Ok((r, ..)) => {
                            if let Err(n) = cx.io.arena.locate(r) {
                                out.push(Reason::own(n));
                            }
                        }
                    },
                    Item::Image { res, .. } => match io.texture(res) {
                        Err(n) => out.push(Reason::own(n)),
                        Ok(t) => {
                            for n in cx.images.survey_texture(&t, false, io.image_uses_of(res)) {
                                out.push(Reason::own(n));
                            }
                        }
                    },
                    Item::ImageTable { res, .. } => match io.table(res) {
                        Err(n) => out.push(Reason::own(n)),
                        Ok(entries) => {
                            // Every entry is read as a plain texture is; a name the entries share is given once.
                            let uses = io.image_uses_of(res);
                            for t in entries.iter().flatten() {
                                for n in cx.images.survey_texture(&t.raw, false, uses) {
                                    if !out.iter().any(|r| r.name == n) {
                                        out.push(Reason::own(n));
                                    }
                                }
                            }
                        }
                    },
                    Item::Sampler { res, .. } | Item::CompareSampler { res, .. } => match io.sampler(res) {
                        Err(n) => out.push(Reason::own(n)),
                        Ok(s) => {
                            let compare = matches!(*item, Item::CompareSampler { .. });
                            if io.paired(bindless, res) {
                                // A sampler held per pair: the object of each mapping its pairs need.
                                for p in io.pairs.iter().filter(|p| p.smp == res) {
                                    match io.pair_uses(p) {
                                        Err(n) => out.push(Reason::own(n)),
                                        Ok(list) => {
                                            for (_, uses) in list {
                                                if let Some(n) = cx.images.survey_sampler_compare(&s, compare, uses) {
                                                    out.push(Reason::own(n));
                                                }
                                            }
                                        }
                                    }
                                }
                            } else {
                                match io.uses_of(res, compare, bindless) {
                                    Err(n) => out.push(Reason::own(n)),
                                    Ok(uses) => {
                                        if let Some(n) = cx.images.survey_sampler_compare(&s, compare, uses) {
                                            out.push(Reason::own(n));
                                        }
                                    }
                                }
                            }
                        }
                    },
                    Item::StorageImage { res, .. } => match io.storage_texture(res) {
                        Err(n) => out.push(Reason::own(n)),
                        Ok(t) => {
                            for n in cx.images.survey_texture(&t, true, ImageUses::default()) {
                                out.push(Reason::own(n));
                            }
                        }
                    },
                    // A bindless image table: each entry's texture, as an `Image` item's.
                    Item::ImageTable { res, .. } => match io.table(res) {
                        Err(n) => out.push(Reason::own(n)),
                        Ok(entries) => {
                            for t in entries.iter().flatten() {
                                for n in cx.images.survey_texture(&t.raw, false, io.image_uses_of(res)) {
                                    out.push(Reason::own(n));
                                }
                            }
                        }
                    },
                    Item::Sgpr { .. } => {}
                    #[cfg(feature = "loop-watchdog")]
                    Item::Watchdog { .. } => {}
                }
            }
        }

        if let (Some(state), Some((tgt, _))) = (&state, &decoded) {
            let area = rect_to_taint(reads::rect_of(state));
            let joined = self.group.as_ref().is_some_and(|g| g.rendering && g.targets == *tgt
                && self.dev.rendering_open(g.cb) && rect_contains(g.area, area));
            if !state.scissors_empty() && !joined {
                for (slot, _) in tgt.colors.iter().enumerate().filter(|(_, t)| t.is_some()) {
                    Self::survey_color(cx, regs, slot as u32, tgt.layered.unwrap_or(1), area, out);
                }
            }
        }
        // What it reads that a command which did not run (or the save) leaves unproven.
        if replay {
            match (&v_items, &p_items) {
                (Ok(v), Ok(p)) => {
                    let dummy = Issue::Auto(0);
                    let (findings, _) = unrun_findings::<false>(cx, pair, [v, p], issue.as_ref().unwrap_or(&dummy), cx.io.arena.submission(at.queue, at.submit), true, None);
                    for f in findings {
                        out.push(Reason::with(f.kind, f.cascade, f.roots));
                    }
                    if issue.is_none() && indexed {
                        out.push(Reason::unknown("index_range"));
                    }
                }
                _ => out.push(Reason::unknown("stage_items")),
            }
            // The old contents of its targets.
            if let (Some(state), Some((tgt, _))) = (&state, &decoded) {
                let reads = reads::reads_of(state, tgt);
                if reads.depth.is_some() || reads.stencil.is_some() {
                    let rect = reads::rect_of(state);
                    let mut refused = false;
                    if let Some(d) = tgt.depth {
                        let all: Vec<String> = cx.images.start_holes(d.base).into_iter().map(|h| h.name).collect();
                        for (why, plane) in [(reads.depth, reads::Plane::Depth), (reads.stencil, reads::Plane::Stencil)] {
                            let names = reads::plane_names(all.clone(), plane == reads::Plane::Stencil);
                            if why.is_some() && !names.is_empty() && !self.wrote.covers(d.base, plane, reads::view_word(regs, plane, 0), rect) {
                                refused = true;
                            }
                        }
                    }
                    if refused {
                        out.push(Reason::own(refusal::TARGET_READ));
                    }
                }
            }
        }
    }
    fn survey_color(cx: &Ctx<'_>, regs: &Regs, slot: u32, layers: u32, area: super::super::images::CoverRect, out: &mut Vec<Reason>) {
        match cx.images.survey_color_target(regs, slot, layers, area) {
            None => out.push(Reason::unknown("color_attachment_view")),
            Some(holes) if !holes.is_empty() => {
                out.push(Reason::own(refusal::COLOR_LOAD_UNPROVEN));
                for hole in holes {
                    let roots = image_roots(cx, hole.addr, None);
                    out.push(Reason::with(hole.name, !roots.is_empty(), roots));
                }
            }
            Some(_) => {}
        }
    }
}

// The run-all visitors use the command's original inputs and the stages actually prepared by the lane.
// They do not use the legacy survey's mutable planning calls or its counter and log sinks.
use allwhy::what_if::{Outcome, wifdraw::{self, Domain, DrawRule, PACKET, REGISTERS}};

const OPCODE: DrawRule = DrawRule::new("draw.packet.opcode", refusal::DRAW_OPCODE_UNSUPPORTED, PACKET);
const PAYLOAD: DrawRule = DrawRule::new("draw.packet.required_words", refusal::DRAW_OPCODE_UNSUPPORTED, PACKET);
const COUNT_PROOF: DrawRule = DrawRule::new("draw.instances.proof", refusal::NUM_INSTANCES_UNSET, "AGC NUM_INSTANCES and private draw count");
const ZERO_WORK: DrawRule = DrawRule::new("draw.packet.zero_work", "-", PACKET);
const INDEX_MAX: DrawRule = DrawRule::new("draw.index.max_size", refusal::INDEX_PAST_MAX_SIZE, PACKET);
const INDEX_BASE_ALIGN: DrawRule = DrawRule::new("draw.index.guest_base_alignment", refusal::INDEX_BASE_MISALIGNED, PACKET);
const INDEX_BASE_ADD: DrawRule = DrawRule::new("draw.index.byte_address", hole::ARENA_GAP, PACKET);
const INDEX_EMPTY: DrawRule = DrawRule::new("draw.index.indirect_backing_count", refusal::BUFFER_EMPTY, "AGC INDEX_BUFFER_SIZE; Vulkan index buffer range");
const INDIRECT_SGPR: DrawRule = DrawRule::new("draw.indirect.sgpr_word", refusal::INDIRECT_SGPR_LOCS, PACKET);
const INDIRECT_FLAGS: DrawRule = DrawRule::new("draw.indirect.multi_flags", "-", PACKET);
const INDIRECT_BASE: DrawRule = DrawRule::new("draw.indirect.set_base", refusal::SET_BASE_UNKNOWN, PACKET);
const INDIRECT_ADD: DrawRule = DrawRule::new("draw.indirect.byte_address", hole::ARENA_GAP, PACKET);
const INDIRECT_COUNT_OFFER: DrawRule = DrawRule::new("draw.indirect.count_feature", refusal::DRAW_INDIRECT_COUNT_UNAVAILABLE, "VUID-vkCmdDrawIndirectCount-None-04445; actual device offer");
const INDIRECT_COUNT_ALIGN: DrawRule = DrawRule::new("draw.indirect.count_address_alignment", refusal::INDIRECT_ARGS_MISALIGNED, PACKET);
const INDIRECT_COUNT: DrawRule = DrawRule::new("draw.indirect.max_draw_count", refusal::MULTI_DRAW_INDIRECT_UNAVAILABLE, "VkPhysicalDeviceLimits.maxDrawIndirectCount");
const INDIRECT_STRIDE: DrawRule = DrawRule::new("draw.indirect.stride", refusal::MULTI_STRIDE, "VUID-vkCmdDrawIndirect-drawCount-00476 and VUID-vkCmdDrawIndexedIndirect-drawCount-00528");
const INDIRECT_INSTANCE: DrawRule = DrawRule::new("draw.indirect.first_instance_offer", refusal::INDIRECT_FIRST_INSTANCE_UNAVAILABLE, "VkPhysicalDeviceFeatures.drawIndirectFirstInstance");
const INDIRECT_RECORDS: DrawRule = DrawRule::new("draw.indirect.versioned_records", "-", "AMD PAL palCmdBuffer.h DrawIndirectArgs and DrawIndexedIndirectArgs; rdna args_body");
const INDIRECT_RECORD_VERSION: DrawRule = DrawRule::new("draw.indirect.record_saved_version", "-", "Ordered capture page versions and native indirect argument placement");
const INDIRECT_RECORD_VERTEX: DrawRule = DrawRule::new("draw.indirect.record_vertex_word", refusal::INDIRECT_BASE_VERTEX, "AMD PAL palCmdBuffer.h; rdna args_body and packet base vertex SGPR location");
const INDIRECT_RECORD_INSTANCE: DrawRule = DrawRule::new("draw.indirect.record_instance_word", refusal::INDIRECT_START_INSTANCE, "AMD PAL palCmdBuffer.h; rdna args_body and packet start instance SGPR location");
const INDIRECT_RECORD_INDEX: DrawRule = DrawRule::new("draw.indirect.record_index_end", refusal::INDIRECT_ARGS_PAST_INDEX_BUFFER, "AMD PAL DrawIndexedIndirectArgs and rdna args_body; Vulkan index buffer range");
const RANGE_SHAPE: DrawRule = DrawRule::new("draw.range.shape", "-", "AGC guest address range; ranges::guest_range");
const RANGE_PLACED: DrawRule = DrawRule::new("draw.range.placement", "-", "command-entry arena ranges");
const RANGE_ALIGN: DrawRule = DrawRule::new("draw.range.device_alignment", "-", "VUID-vkCmdBindIndexBuffer-offset-08783 and VUID-vkCmdDrawIndirect-offset-02710");
const RANGE_WRITER: DrawRule = DrawRule::new("draw.range.writer", "-", "ordered Unrun range book at command entry");
const RANGE_VERSION: DrawRule = DrawRule::new("draw.range.saved_version", "-", "ordered save page versions and arena holes");
const INDEX_BINDING: DrawRule = DrawRule::new("draw.index.exact_device_binding", "index_buffer_exact_binding_unavailable", "VkPhysicalDeviceMaintenance5Features.maintenance5 and backing buffer extent");
const CB_GEOMETRY_MODE: DrawRule = DrawRule::new("draw.geometry.cb_mode", targets::refusal::CB_MODE_UNSUPPORTED, REGISTERS);
const DEPTH_LOAD: DrawRule = DrawRule::new("draw.depth.load_contents", refusal::TARGET_READ, "Vulkan VkAttachmentLoadOp; depth/stencil overwrite ledger and initial content holes");
pub(super) const RESOLVE_VIEW: DrawRule = DrawRule::new("draw.resolve.target_view", "-", "Vulkan VkRenderingAttachmentInfo; native attachment bind result");
pub(super) const RESOLVE_ALIAS: DrawRule = DrawRule::new("draw.resolve.distinct_images", refusal::COLOR_SLOTS_ALIAS_RESOLVE, "Vulkan multisample resolve attachment; native image identity");
pub(super) const TARGET_DECODE: DrawRule = DrawRule::new("draw.targets.decoded", "-", "AMD CB/DB and raster registers; native target decoder");
pub(super) const NATIVE_DRAW: DrawRule = DrawRule::new("draw.native.result", "-", "actual draw recorder and canonical draw verdict");
pub(super) const NATIVE_TAINT: DrawRule = DrawRule::new("draw.native.clean_inputs", "-", "command-local Unrun taint book");
const STAGE_SOURCE: &str = "saved game shader, AMD RDNA2 ISA operands and translated stage binding contract";
pub(super) const DRAW_START: DrawRule = DrawRule::new("draw.recorder.start", "-", "actual device recorder draw-start result");
pub(super) const ISSUE_PLANNED: DrawRule = DrawRule::new("draw.packet.geometry_planned", "-", PACKET);
pub(super) const STAGE_PREPARE: DrawRule = DrawRule::new("draw.stage.prepared", refusal::STAGE_PREPARE_FAILED, STAGE_SOURCE);
pub(super) const PROGRAM_STORE: DrawRule = DrawRule::new("draw.program.store", "-", "native graphics store and translated graphics key");
pub(super) const DEPTH_OVERWRITE: DrawRule = DrawRule::new("draw.depth.overwrite_coverage", "-", "Vulkan rasterization and game vertex positions; current native depth/stencil plane producer proof");
pub(super) const TARGET_NATIVE_BIND: DrawRule = DrawRule::new("draw.target.native_binding", "-", "actual native image-store attachment result");
pub(super) const INERT_REGISTERS: DrawRule = DrawRule::new("draw.inert_registers", "-", REGISTERS);
pub(super) const INERT_STAGE_CODE: DrawRule = DrawRule::new("draw.inert_stage_code", "-", STAGE_SOURCE);
pub(super) use wifdraw::INERT_DEPTH_SETUP;
pub(super) const RESOLVE_SOURCE_LOAD: DrawRule = DrawRule::new("draw.resolve.source_load_plan", "-", "Vulkan VkAttachmentLoadOp and native color load plan");
pub(super) const RESOLVE_RECORDING: DrawRule = DrawRule::new("draw.resolve.recording", "-", "Vulkan VkRenderingInfo; actual image-use, command buffer and begin-rendering results");
pub(super) const REFUSED_WRITERS: DrawRule = DrawRule::new("draw.refused_writer_set", "-", "command-ordered native Unrun range and image ledger");
const STAGE_INPUT: DrawRule = DrawRule::new("draw.stage.input_version", "-", "command-entry save versions and Unrun producer book");
const STAGE_ITEM: DrawRule = DrawRule::new("draw.stage.items", "-", STAGE_SOURCE);
const STAGE_BUFFER: DrawRule = DrawRule::new("draw.stage.buffer_descriptor", "-", "AMD RDNA2 ISA Tables 33/37 and native shader buffer access");
const STAGE_IMAGE: DrawRule = DrawRule::new("draw.stage.image_descriptor", "-", "AMD RDNA2 ISA Tables 45/47 and native shader image access");
const STAGE_TABLE: DrawRule = DrawRule::new("draw.stage.table_descriptor", "-", STAGE_SOURCE);
const STAGE_SAMPLER: DrawRule = DrawRule::new("draw.stage.sampler_descriptor", "-", "AMD RDNA2 ISA Table 46; native Vulkan sampler");
pub(super) const STAGE_DYNAMIC: DrawRule = DrawRule::new("draw.stage.device_selection", "-", STAGE_SOURCE);
const RESOURCE_DESCENDANTS: DrawRule = DrawRule::new("draw.stage.resource_descendants", "-", STAGE_SOURCE);
pub(super) const STAGE_GUEST_SYNC: DrawRule = DrawRule::new("draw.stage.buffer_image_sync", "-", "Vulkan buffer/image copy availability and native image ledger");
const STAGE_SLOT: DrawRule = DrawRule::new("draw.stage.instance_location", "-", PACKET);
const STAGE_BIND: DrawRule = DrawRule::new("draw.program.stage_bindings", refusal::STORE_BINDINGS_DIFFER, STAGE_SOURCE);
const STAGE_SAMPLER_USE: DrawRule = DrawRule::new("draw.program.sampler_view_use", "-", "AMD RDNA2 ISA Table 46 and sampled image/sampler pair");
const STAGE_SAMPLER_SPEC: DrawRule = DrawRule::new("draw.program.sampler_compatible", "-", "Vulkan VkSamplerCreateInfo and bound texture usage");
const PIXEL_INVOKED: DrawRule = DrawRule::new("draw.stage.pixel_invocation", "-", "AMD DB_SHADER_CONTROL and DB_ALPHA_TO_MASK with decoded targets");
const DRAW_STATE: DrawRule = DrawRule::new("draw.stage.draw_state_descendants", "-", REGISTERS);
const FRAMEBUFFER_EXTENT: DrawRule = DrawRule::new("draw.state.attachless_extent", targets::refusal::ATTACHLESS_AREA_OVER_DEVICE, "VkPhysicalDeviceLimits.maxFramebufferWidth and maxFramebufferHeight");
const SAMPLE_SHADING: DrawRule = DrawRule::new("draw.state.sample_shading_offer", "-", "VkPhysicalDeviceFeatures.sampleRateShading; msaa::sample_shading_offered");
const PIXEL_DRAW: DrawRule = DrawRule::new("draw.state.pixel_execution", "-", "AMD DB_SHADER_CONTROL and VK_AMD_shader_early_and_late_fragment_tests");
const STATE_DECODE: DrawRule = DrawRule::new("draw.state.decoded", "-", REGISTERS);
const SCISSOR: DrawRule = DrawRule::new("draw.state.scissors", "-", "AMD scissor registers; Vulkan dynamic scissor");
const INSTANCE_TABLE: DrawRule = DrawRule::new("draw.stage.instance_table", "-", PACKET);
pub(super) const STAGE_EMPTY_BUFFER: DrawRule = DrawRule::new("draw.stage.empty_buffer", refusal::BUFFER_EMPTY, "VkPhysicalDeviceRobustness2FeaturesEXT.nullDescriptor");
pub(super) const STAGE_STORAGE_STAGE: DrawRule = DrawRule::new("draw.stage.image_storage_stage", refusal::STORAGE_IMAGE_VERTEX, STAGE_SOURCE);
pub(super) const STAGE_TABLE_SHAPE: DrawRule = DrawRule::new("draw.stage.image_table_extent", "-", "Native runtime image-table layout and bindless::table_gate");
const STAGE_TABLE_SELECTION: DrawRule = DrawRule::new("draw.stage.image_table_selection", "-", STAGE_SOURCE);
const PIXEL_STORAGE: DrawRule = DrawRule::new("draw.program.pixel_storage_order", "-", "AMD RDNA2 ISA shader storage and Vulkan fragment operation ordering");
const PIXEL_TESTS: DrawRule = DrawRule::new("draw.program.pixel_tests_declaration", targets::refusal::PS_SHADER_CONTROL_DIFFERS, REGISTERS);
const PIXEL_POPS: DrawRule = DrawRule::new("draw.program.pixel_interlock_declaration", targets::refusal::PS_SHADER_CONTROL_DIFFERS, REGISTERS);
const PIXEL_POPS_PROOF: DrawRule = DrawRule::new("draw.program.pixel_interlock_delivery", "-", REGISTERS);
const DRAW_RESOLVE_JOBS: DrawRule = DrawRule::new("draw.program.resolver_capacity", resolve::refusal::TOO_MANY, "native resolver job limit");
const DRAW_RESOLVE_RING: DrawRule = DrawRule::new("draw.program.resolver_available", resolve::refusal::NO_RING, "actual native resolver ring");
const MRT_CLASSES: DrawRule = DrawRule::new("draw.program.mrt_classes", "-", "Vulkan fragment output and attachment format compatibility");

impl<C: allwhy::Census, P: PicturePolicy, W: allwhy::what_if::Policy> DrawLane<C, P, W> {
    pub(super) fn what_if_prefix(&self, c: &CommandCtx<'_>, cx: &Ctx<'_>, visit: &mut DrawVisit<'_>) {
        let indexed = super::super::regs::regvalid::indexed_geometry(c.opcode);
        let words = draw_packet_words(c.opcode);
        visit.check(OPCODE, 0, Outcome::Exact(draw_opcode_supported(c.opcode)), Some(u64::from(c.opcode)));
        let instances = instance_count_proof::<false>(c).result;
        visit.result(COUNT_PROOF, 0, &instances, instances.as_ref().ok().map(|_| u64::from(c.num_instances)));
        if words == 0 {
            return;
        }
        if instances.is_err() {
            missing_count_delivery(visit);
        }
        let mode = c.regs.proven_addr(targets::CB_COLOR_CONTROL).then(|| targets::cb_mode(c.regs));
        targets::what_if_pops(c.regs, mode, || self.dev.pixel_interlock(), visit);
        let geometry = |visit: &mut DrawVisit<'_>| {
            // The target decoder's own check rejects unknown mode encodings after the VGT gate.
            if let Some(mode) = mode {
                production(Some(visit), CB_GEOMETRY_MODE, 0, Some(u64::from(mode)), targets::geometry_mode_check::<true>(mode));
            } else {
                // MODE is three bits; mode 3 dispatches the separate resolve route.
                let feasible = 0xff & !(1 << targets::CB_MODE_RESOLVE);
                let passes = geometry_mode_partition(visit);
                let outcome = wifdraw::field_subset(feasible, |mode| passes & (1 << mode) != 0);
                visit.check(CB_GEOMETRY_MODE, 0, outcome, None);
            }
            production(Some(visit), PAYLOAD, 0, Some(c.payload.len() as u64), draw_packet_body::<true>(c));
            let packet = |i| c.payload.get(i).copied();
            let index = |base, offset, count, visit: &mut DrawVisit<'_>| self.what_if_index_range(c, cx, base, offset, count, visit);
            match c.opcode {
                op::DRAW_INDEX_AUTO => what_if_zero(visit, packet(0)),
                op::DRAW_INDEX_OFFSET_2 | op::DRAW_INDEX_2 => {
                    let packet_base = c.opcode == op::DRAW_INDEX_2;
                    let count = packet(if packet_base { 3 } else { 2 });
                    let offset = if packet_base { Some(0) } else { packet(1) };
                    let max = packet(0);
                    match (max, offset, count) {
                        (Some(max), Some(offset), Some(count)) => {
                            visit.check(INDEX_MAX, 0, Outcome::Exact(index_end_fits(max, offset, count)), Some(u64::from(max)));
                        }
                        _ => {
                            // The widened sum is monotone in each summand and the
                            // allowed limit. These are the two extrema over all
                            // completions of the operands that are missing.
                            let mut probe = |limit, start, len| {
                                let class = if u64::from(start) + u64::from(len) <= u64::from(limit) { "within" } else { "past" };
                                if let Some(mut evaluation) = visit.packet_field_evaluation(INDEX_MAX, 0, "indexed_span", class) {
                                    admit_packet_index_extent(&mut evaluation, limit, start, len)
                                } else {
                                    index_end_fits(limit, start, len)
                                }
                            };
                            let low = probe(max.unwrap_or(u32::MAX), offset.unwrap_or(0), count.unwrap_or(0));
                            let high = probe(max.unwrap_or(0), offset.unwrap_or(u32::MAX), count.unwrap_or(u32::MAX));
                            let outcome = if low || !high { Outcome::DrawDomain(Domain::IndexEnd { max, offset, count }) }
                                else { Outcome::Unresolved("index_extent_order_disagrees_with_native_predicate") };
                            visit.check(INDEX_MAX, 0, outcome, max.map(u64::from));
                        }
                    }
                    what_if_zero(visit, count);
                    let base = if packet_base { packet(1).zip(packet(2)).map(|(lo, hi)| u64::from(lo) | u64::from(hi) << 32) } else { Some(c.index_base) };
                    index(base, offset, count, visit);
                }
                _ => self.what_if_indirect(c, cx, indexed, words == 9, visit),
            }
        };
        match mode {
            Some(targets::CB_MODE_RESOLVE) => visit.check(PAYLOAD, 0, Outcome::NotApplicable("cb_resolve"), None),
            Some(_) => geometry(visit),
            None => visit.guarded("CB_COLOR_CONTROL.MODE!=3", geometry),
        }
    }

    fn what_if_index_range(&self, c: &CommandCtx<'_>, cx: &Ctx<'_>, base: Option<u64>, offset: Option<u32>, count: Option<u32>, visit: &mut DrawVisit<'_>) {
        let for_width = |width: u64, visit: &mut DrawVisit<'_>| {
            if let Some(base) = base {
                production(Some(visit), INDEX_BASE_ALIGN, 0, Some(base), range_offset_aligned_check::<true>(base, width));
            } else {
                alignment_partition(visit, INDEX_BASE_ALIGN, 0, width);
            }
            if count == Some(0) {
                visit.check(RANGE_SHAPE, 0, Outcome::NotApplicable("no_index_fetch"), None);
                return;
            }
            let Some((base, offset)) = base.zip(offset) else {
                if let Some(base) = base.filter(|base| range_offset_aligned(*base, width)) {
                    index_offset_partition(base, width, visit);
                } else if base.is_none() && let Some(offset) = offset {
                    index_base_partition(offset, width, visit);
                }
                visit.check(INDEX_BASE_ADD, 0, Outcome::Unresolved("joint_index_address_or_offset_absent"), base);
                return;
            };
            let decision = index_start_check::<true>(base, offset, width);
            let start = production(Some(visit), INDEX_BASE_ADD, 0, decision.value, decision);
            if let Some((base, count)) = start.zip(count) {
                let range = GuestRange { base, len: u64::from(count) * width };
                let placed = what_if_range(c, cx, 0, range, width, refusal::INDEX_BASE_MISALIGNED, refusal::INDEX_UNRUN_WRITER, visit);
                let decision = self.index_binding_proof_check::<true>(cx.io.arena, placed.map(|buf| Place { range, buf }));
                if decision.value.is_some() {
                    let _ = production(Some(visit), INDEX_BINDING, 0, None, decision);
                } else {
                    visit.check(INDEX_BINDING, 0, Outcome::Unresolved("index_backing_unplaced"), None);
                }
            } else if let Some(start) = start {
                missing_index_range_shape(visit, start, width);
            } else {
                visit.check(RANGE_SHAPE, 0, Outcome::Unresolved("index_range_extent_absent"), None);
            }
        };
        if c.regs.proven_addr(0x3090c) {
            if let Ok((_, width)) = index_type_of(c.regs, || false) {
                for_width(width, visit);
            } else {
                visit.check(INDEX_BASE_ALIGN, 0, Outcome::NotApplicable("unsupported_index_type"), base);
            }
        } else {
            visit.guarded("INDEX_TYPE=0", |visit| for_width(2, visit));
            visit.guarded("INDEX_TYPE=1", |visit| for_width(4, visit));
        }
    }

    fn what_if_indirect(&self, c: &CommandCtx<'_>, cx: &Ctx<'_>, indexed: bool, multi: bool, visit: &mut DrawVisit<'_>) {
        let word = |i| c.payload.get(i).copied();
        what_if_sgpr(visit, word(1), false);
        what_if_sgpr(visit, word(2), true);
        let base_proof = indirect_base_proof::<false>(c).result;
        let operand = base_proof.as_ref().ok().copied();
        visit.result(INDIRECT_BASE, 0, &base_proof, operand);
        let base = if let Ok(base) = base_proof {
            if let Some(offset) = word(0) {
                production(Some(visit), INDIRECT_ADD, 0, Some(u64::from(offset)), indirect_start_check::<true>(base, offset))
            } else {
                // A wider unsigned sum succeeds exactly up to its
                // overflow boundary. Its upper class may be empty.
                let max = (u64::MAX - base).min(u64::from(u32::MAX)) as u32;
                indirect_address_partition(base, visit);
                visit.check(INDIRECT_ADD, 0, Outcome::Interval { pass_through: max }, None);
                None
            }
        } else {
            missing_set_base_delivery(visit);
            visit.check(INDIRECT_ADD, 0, Outcome::Unresolved("set_base_value_absent"), None);
            None
        };
        let caps = self.dev.caps();
        let record = record_bytes(indexed);
        let (count, stride) = if multi {
            let flags = word(3);
            for (part, (mask, reason)) in [(INDIRECT_DRAW_INDEX_LOC, refusal::INDIRECT_SGPR_LOCS),
                (INDIRECT_START_INDEX_ENABLE, if indexed { refusal::INDIRECT_SGPR_LOCS } else { refusal::MULTI_RESERVED_BITS }),
                (INDIRECT_DRAW_INDEX_ENABLE, refusal::MULTI_DRAW_INDEX), (INDIRECT_USE_VGPRS, refusal::MULTI_USE_VGPRS)].into_iter().enumerate() {
                capture_mask(visit, INDIRECT_FLAGS, part as u8, flags, mask, Some(reason));
            }
            let count = word(4);
            let count_use = |visit: &mut DrawVisit<'_>| {
                production(Some(visit), INDIRECT_COUNT_OFFER, 0, None, indirect_count_offer::<true>(&*self.dev));
                capture_mask(visit, INDIRECT_COUNT_ALIGN, 0, word(5), INDIRECT_COUNT_ALIGNMENT, None);
                if count == Some(0) {
                    visit.check(RANGE_SHAPE, 1, Outcome::NotApplicable("zero_draw_count"), None);
                } else if let Some((lo, hi)) = word(5).zip(word(6)) {
                    let range = GuestRange { base: u64::from(lo) | u64::from(hi) << 32, len: 4 };
                    what_if_range(c, cx, 1, range, 4, refusal::INDIRECT_ARGS_MISALIGNED, refusal::INDIRECT_ARGS_UNRUN_WRITER, visit);
                } else {
                    visit.check(RANGE_SHAPE, 1, Outcome::Unresolved("indirect_count_address_absent"), None);
                }
            };
            match flags {
                Some(flags) if flags & (1 << 30) != 0 => count_use(visit),
                Some(_) => visit.check(INDIRECT_COUNT_OFFER, 0, Outcome::NotApplicable("count_indirect_disabled"), None),
                None => visit.guarded("COUNT_INDIRECT_ENABLE=1", count_use),
            }
            what_if_zero(visit, count);
            if let Some(count) = count {
                visit.check(INDIRECT_COUNT, 0, Outcome::Exact(indirect_count_fits(count, caps.max_indirect_count)), Some(u64::from(count)));
            } else {
                let outcome = what_if_indirect_capacity(visit, caps.max_indirect_count);
                visit.check(INDIRECT_COUNT, 0, outcome, None);
            }
            let stride = word(7);
            let stride_rule = |visit: &mut DrawVisit<'_>| {
                if let Some(stride) = stride {
                    visit.check(INDIRECT_STRIDE, 0, Outcome::Exact(indirect_stride_ok(stride, record)), Some(u64::from(stride)));
                } else {
                    // Each stride is below the minimum, aligned and at
                    // least the minimum, or at least the minimum but unaligned.
                    what_if_stride(visit, record);
                }
            };
            match count {
                Some(count) if count > 1 => stride_rule(visit),
                Some(_) => visit.check(INDIRECT_STRIDE, 0, Outcome::NotApplicable("draw_count_at_most_one"), None),
                None => visit.guarded("draw_count>1", stride_rule),
            }
            (count, if count == Some(1) { Some(record as u32) } else { stride })
        } else {
            (Some(1), Some(record as u32))
        };
        if count == Some(0) {
            visit.check(INDIRECT_INSTANCE, 0, Outcome::NotApplicable("zero_draw_count"), None);
            visit.check(INDIRECT_RECORDS, 0, Outcome::NotApplicable("zero_draw_count"), None);
            return;
        }
        production(Some(visit), INDIRECT_INSTANCE, 0, None, indirect_first_instance_offered_check::<true>(caps));
        if let Some((base, (count, stride))) = base.zip(count.zip(stride)) {
            let range = GuestRange { base, len: u64::from(count - 1) * u64::from(stride) + record };
            what_if_range(c, cx, 2, range, 4, refusal::INDIRECT_ARGS_MISALIGNED, refusal::INDIRECT_ARGS_UNRUN_WRITER, visit);
        } else {
            visit.check(RANGE_SHAPE, 2, Outcome::Unresolved("indirect_record_base_count_or_stride_absent"), base);
        }
        if indexed {
            production(Some(visit), INDEX_EMPTY, 0, Some(u64::from(c.index_count)), indirect_index_backing::<true>(c.index_count));
            self.what_if_index_range(c, cx, Some(c.index_base), Some(0), Some(c.index_count), visit);
        }
        // AMD PAL PFP DRAW_*_INDIRECT_MULTI names count, countAddr, and stride separately.
        // Vulkan vkCmdDrawIndexedIndirectCount: "the minimum of the count specified
        // in countBuffer and maxDrawCount" selects the executed prefix.
        // Inspect up to the packet count. An unsaved span shares word domains over
        // its whole ordinal interval.
        let sub = cx.io.arena.submission(c.queue, c.submit);
        let count_enabled = if multi { word(3).map(|flags| flags & (1 << 30) != 0) } else { Some(false) };
        let selected = match count_enabled {
            Some(false) => count.map(|count| rdna::kernels::selected_draw_arguments(count, None)),
            Some(true) => word(5).zip(word(6)).and_then(|(lo, hi)| {
                let address = u64::from(lo) | (u64::from(hi) << 32);
                read_argument_word(cx, sub, address).exact.zip(count)
                    .map(|(word, max)| rdna::kernels::selected_draw_arguments(max, Some(word)))
            }),
            None => None,
        };
        visit.guarded("argument_resolver_reached", |visit| {
            use wifdraw::RecordExecution;
            if let Some(selection) = selected {
                visit.survey(SurveyPredicate::from_branch(DrawBranch::indirect_record_selection(selection)),
                    0, Some(u64::from(selection.count())), None, Some("selected_indirect_records"));
            } else {
                // min(count_word, max) enters the resolver loop iff both unsigned
                // inputs are nonzero. For an unproved input, zero and nonzero
                // exhaust its domain and are independent of the other operand.
                let selections = [0, 1].into_iter().flat_map(|word| {
                    [count.unwrap_or(0), count.unwrap_or(1)].into_iter().map(move |max| {
                        DrawBranch::indirect_record_selection(rdna::kernels::selected_draw_arguments(max, Some(word)))
                    })
                });
                visit.production_partition(INDIRECT_RECORDS, 0, Outcome::DrawDomain(Domain::IndirectSelection { max: count }), None, selections);
            }
            let evaluate_records = |visit: &mut DrawVisit<'_>| {
                let inspect = |visit: &mut DrawVisit<'_>, first, end, execution, address: Option<u64>| {
                    visit.indirect_records(first, end, execution, |visit| {
                        let args: [ArgumentWord; 5] = std::array::from_fn(|i| {
                            if i == 4 && !indexed {
                                return ArgumentWord::default();
                            }
                            address.and_then(|addr: u64| addr.checked_add(i as u64 * 4))
                                .map_or_else(ArgumentWord::default, |addr| read_argument_word(cx, sub, addr))
                        });
                        if let Some(base) = address {
                            let range = GuestRange { base, len: record };
                            if draw_range_shape::<false>(range).result.is_ok()
                                && draw_range_placement::<false>(cx.io.arena, range).result.is_ok()
                            {
                                let version = saved_indirect_record_version(visit, cx.io.arena, sub, range, first,
                                    "addressable_argument_record", rdna::seal::Provenance::Premise {
                                        missing: "the native resolver reaches this addressable ordinal",
                                        preserved: "the placed record byte range and its submission's save map",
                                    });
                                visit.named(INDIRECT_RECORD_VERSION, 0, Outcome::Exact(version.is_none()), address,
                                    version.map_or("-", save_kind_name));
                            } else {
                                visit.check(INDIRECT_RECORD_VERSION, 0, Outcome::Unresolved("indirect_record_range_unplaced"), address);
                            }
                        }
                        if args[..(record / 4) as usize].iter().any(|arg| arg.exact.is_none()) {
                            visit.check(INDIRECT_RECORD_VERSION, 0, Outcome::Unresolved("indirect_record_bytes_not_in_capture"), address);
                        }
                        visit_indirect_record(visit, indexed, word(2), c.index_count, args);
                    });
                };
                let mut inspect_span = |first, end: Option<u32>, address| match selected.map(|selection| selection.count()) {
                    Some(prefix) if first >= prefix => inspect(visit, first, end, RecordExecution::NotSelected, address),
                    Some(prefix) if end.is_some_and(|end| end > prefix) => {
                        // Only a missing-byte span can cross the prefix. Saved records arrive singly.
                        debug_assert!(address.is_none());
                        inspect(visit, first, Some(prefix), RecordExecution::Selected, None);
                        inspect(visit, prefix, end, RecordExecution::NotSelected, None);
                    }
                    Some(_) => inspect(visit, first, end, RecordExecution::Selected, address),
                    None => inspect(visit, first, end, RecordExecution::Unknown, address),
                };
                match (count, base, stride) {
                    (Some(n), Some(base), Some(stride)) if indirect_stride_ok(stride, record) => {
                        walk_argument_array(cx.io.arena, base, u64::from(stride), record, n, |first, end, address| {
                            inspect_span(first, Some(end), address);
                        });
                    }
                    (_, _, Some(stride)) if count.is_some_and(|n| n > 1) && !indirect_stride_ok(stride, record) => {
                        visit.check(INDIRECT_RECORD_VERSION, 0, Outcome::NotApplicable("invalid_indirect_stride"), None);
                    }
                    _ => inspect_span(0, count, None),
                }
            };
            if selected.is_some() {
                evaluate_records(visit);
            } else {
                visit.guarded("record_ordinal<runtime_selected_count", evaluate_records);
            }
        });
    }

    pub(super) fn observe_prefix(&self, at: &At, c: &CommandCtx<'_>, cx: &Ctx<'_>, evidence: &mut allwhy::Evidence, mut shadow: Option<&mut DrawVisit<'_>>) -> bool {
        let indexed = super::super::regs::regvalid::indexed_geometry(c.opcode);
        if !draw_opcode_supported(c.opcode) {
            evidence.failure(refusal::DRAW_OPCODE_UNSUPPORTED);
            return false;
        }
        if c.predicated {
            evidence.failure(refusal::DRAW_PREDICATED);
        }
        let regs = c.regs;
        super::super::regs::regvalid::observe_draw(regs, c.opcode, evidence);
        observe_result(instance_count_proof::<false>(c).result, evidence);
        let mode = regs.proven_addr(targets::CB_COLOR_CONTROL).then(|| targets::cb_mode(regs));
        let resolve = mode.map(|m| m == targets::CB_MODE_RESOLVE);
        if regs.proven_addr(targets::DB_SHADER_CONTROL) {
            targets::observe_pops(targets::ctx(regs, targets::DB_SHADER_CONTROL), resolve, || self.dev.pixel_interlock(), evidence);
        } else {
            evidence.unevaluated("pops_request:db_shader_control");
        }
        match resolve {
            Some(true) => {
                if super::super::regs::regvalid::draw(regs, c.opcode).is_ok() {
                    targets::observe_resolve(regs, evidence);
                    for slot in [0, 1] {
                        observe_target(cx, regs, Some(slot), None, evidence, shadow.as_deref_mut());
                    }
                } else {
                    evidence.unevaluated("resolve_attachments:register_proof");
                }
                return false;
            }
            None => {
                evidence.unevaluated("draw_geometry_or_resolve:cb_mode");
                return false;
            }
            Some(false) => {}
        }
        vgt::observe(regs, indexed, evidence);
        self.observe_geometry_packet(at, c, cx, indexed, evidence)
    }

    fn observe_geometry_packet(&self, at: &At, c: &CommandCtx<'_>, cx: &Ctx<'_>, indexed: bool, evidence: &mut allwhy::Evidence) -> bool {
        let regs = c.regs;
        let multi = matches!(c.opcode, op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDIRECT_MULTI);
        let initiator = match c.opcode {
            op::DRAW_INDEX_AUTO => 1,
            op::DRAW_INDEX_OFFSET_2 => 3,
            op::DRAW_INDEX_2 => 4,
            _ if multi => 8,
            _ => 3,
        };
        if let Some(&value) = c.payload.get(initiator) {
            vgt::observe_initiator(value, if indexed { 0 } else { 2 }, evidence);
        } else {
            evidence.failure(refusal::DRAW_OPCODE_UNSUPPORTED);
            evidence.unevaluated("draw_initiator:packet");
        }
        let sub = cx.io.arena.submission(at.queue, at.submit);
        let index_width = |evidence: &mut allwhy::Evidence| {
            if !regs.proven_addr(0x3090c) {
                evidence.unevaluated("draw_index_type:register_proof");
                return None;
            }
            match index_type_of(regs, || self.dev.caps().index_uint8) {
                Ok((_, width)) => Some(width),
                Err(name) => {
                    evidence.failure(name);
                    None
                }
            }
        };
        let index = |base: u64, offset: u32, count: u32, width: u64, name, evidence: &mut allwhy::Evidence| {
            if !range_offset_aligned(base, width) {
                evidence.failure(refusal::INDEX_BASE_MISALIGNED);
            }
            observe_restart(regs, width, evidence);
            if let Some(base) = index_start(base, offset, width) {
                observe_range(cx, sub, GuestRange { base, len: u64::from(count) * width }, width, refusal::INDEX_BASE_MISALIGNED, name, evidence);
            } else {
                evidence.failure(hole::ARENA_GAP);
            }
        };
        match c.opcode {
            op::DRAW_INDEX_AUTO => c.payload.first().is_none_or(|&count| !zero_draw_count(count)),
            op::DRAW_INDEX_2 | op::DRAW_INDEX_OFFSET_2 => {
                let in_packet = c.opcode == op::DRAW_INDEX_2;
                let width = index_width(evidence);
                let count = c.payload.get(initiator - 1).copied();
                let offset = if in_packet { Some(0) } else { c.payload.get(1).copied() };
                let base = if in_packet {
                    c.payload.get(1).zip(c.payload.get(2)).map(|(&lo, &hi)| u64::from(lo) | u64::from(hi) << 32)
                } else {
                    Some(c.index_base)
                };
                if let Some(((count, offset), max)) = count.zip(offset).zip(c.payload.first()) {
                    if !index_end_fits(*max, offset, count) {
                        evidence.failure(refusal::INDEX_PAST_MAX_SIZE);
                    }
                } else {
                    evidence.unevaluated("draw_index_max_size:packet");
                }
                if count == Some(0) {
                    if let Some((base, width)) = base.zip(width) {
                        if !range_offset_aligned(base, width) { evidence.failure(refusal::INDEX_BASE_MISALIGNED); }
                    }
                    return false;
                }
                if let Some((((base, offset), count), width)) = base.zip(offset).zip(count).zip(width) {
                    index(base, offset, count, width, refusal::UNRUN_WRITER_READ, evidence);
                } else {
                    evidence.unevaluated("draw_index_range:packet_or_type");
                }
                true
            }
            _ => {
                if c.payload.get(1).is_some_and(|&v| !clear_packet_bits(v, u32::MAX))
                    || c.payload.get(2).is_some_and(|&v| !indirect_start_loc(v))
                {
                    evidence.failure(refusal::INDIRECT_SGPR_LOCS);
                }
                let base = if let Ok(base) = indirect_base_proof::<false>(c).result {
                    c.payload.first().and_then(|&offset| {
                        match indirect_start(base, offset) {
                            Some(base) => Some(base),
                            None => { evidence.failure(hole::ARENA_GAP); None }
                        }
                    })
                } else {
                    evidence.failure(refusal::SET_BASE_UNKNOWN);
                    None
                };
                let record = record_bytes(indexed);
                let caps = self.dev.caps();
                let shape = if multi {
                    if let Some(&flags) = c.payload.get(3) {
                        if !clear_packet_bits(flags, INDIRECT_DRAW_INDEX_LOC) || (indexed && !clear_packet_bits(flags, INDIRECT_START_INDEX_ENABLE)) {
                            evidence.failure(refusal::INDIRECT_SGPR_LOCS);
                        }
                        if !indexed && !clear_packet_bits(flags, INDIRECT_START_INDEX_ENABLE) { evidence.failure(refusal::MULTI_RESERVED_BITS); }
                        if !clear_packet_bits(flags, INDIRECT_DRAW_INDEX_ENABLE) { evidence.failure(refusal::MULTI_DRAW_INDEX); }
                        if !clear_packet_bits(flags, INDIRECT_USE_VGPRS) { evidence.failure(refusal::MULTI_USE_VGPRS); }
                        if flags & (1 << 30) != 0 {
                            if !self.dev.has_draw_indirect_count() {
                                evidence.failure(refusal::DRAW_INDIRECT_COUNT_UNAVAILABLE);
                            }
                            if c.payload.get(5).is_some_and(|&v| !clear_packet_bits(v, INDIRECT_COUNT_ALIGNMENT)) {
                                evidence.failure(refusal::INDIRECT_ARGS_MISALIGNED);
                            }
                            if let Some((&lo, &hi)) = c.payload.get(5).zip(c.payload.get(6)) {
                                if c.payload.get(4).is_some_and(|&count| !zero_draw_count(count)) {
                                    let base = u64::from(lo) | u64::from(hi) << 32;
                                    observe_range(cx, sub, GuestRange { base, len: 4 }, 4, refusal::INDIRECT_ARGS_MISALIGNED, refusal::INDIRECT_ARGS_UNRUN_WRITER, evidence);
                                }
                            } else {
                                evidence.unevaluated("draw_indirect_count_range:packet");
                            }
                        }
                    }
                    if c.payload.get(4) == Some(&0) {
                        return false;
                    }
                    c.payload.get(4).copied().zip(c.payload.get(7).copied()).map(|(count, stride)| {
                        if !indirect_count_fits(count, caps.max_indirect_count) {
                            evidence.failure(refusal::MULTI_DRAW_INDIRECT_UNAVAILABLE);
                        }
                        if count > 1 && !indirect_stride_ok(stride, record) {
                            evidence.failure(refusal::MULTI_STRIDE);
                        }
                        (count, if count > 1 { stride } else { record as u32 })
                    })
                } else {
                    Some((1, record as u32))
                };
                if !indirect_first_instance_offered(caps) {
                    evidence.failure(refusal::INDIRECT_FIRST_INSTANCE_UNAVAILABLE);
                }
                if let Some((base, (count, stride))) = base.zip(shape) {
                    let len = u64::from(count - 1) * u64::from(stride) + record;
                    observe_range(cx, sub, GuestRange { base, len }, 4, refusal::INDIRECT_ARGS_MISALIGNED, refusal::INDIRECT_ARGS_UNRUN_WRITER, evidence);
                } else {
                    evidence.unevaluated("draw_indirect_arguments:packet_or_base");
                }
                if indexed {
                    if zero_draw_count(c.index_count) {
                        evidence.failure(refusal::BUFFER_EMPTY);
                    } else if let Some(width) = index_width(evidence) {
                        index(c.index_base, 0, c.index_count, width, refusal::INDEX_UNRUN_WRITER, evidence);
                    } else {
                        evidence.unevaluated("draw_indirect_index_range:index_type");
                    }
                }
                true
            }
        }
    }

    pub(super) fn unknown_stages(evidence: &mut allwhy::Evidence, input: &str) {
        for check in ["draw_targets:pixel_exports", "draw_store:shader_key", "draw_vertex_resources", "draw_pixel_resources", "draw_shader_io", "draw_attachment_load", "draw_stage_feedback"] {
            evidence.unevaluated(format!("{check}:{input}"));
        }
    }

    pub(super) fn observe_stages(&self, at: &At, c: &CommandCtx<'_>, cx: &Ctx<'_>, pair: &StagePair, strict_inputs: bool, evidence: &mut allwhy::Evidence, mut shadow: Option<&mut DrawVisit<'_>>) {
        let regs = c.regs;
        if !strict_inputs {
            Self::unknown_stages(evidence, "stage_stand_in");
            targets::observe_geometry(regs, None, &crate::gpu::offer_modes::current(), evidence);
            if let Some(visit) = &mut shadow {
                let mut private = allwhy::Evidence::default();
                visit.with_tainted_inputs("tainted_run_all_stage_inputs", |visit| {
                    self.observe_stages(at, c, cx, pair, true, &mut private, Some(visit));
                });
            }
            return;
        }
        let sel = ColorSelect::of(regs, pair.pixel.as_ref().map_or(0, |p| p.mrt_mask));
        let regs_proved = super::super::regs::regvalid::draw(regs, c.opcode).is_ok();
        let modes = crate::gpu::offer_modes::current();
        targets::observe_geometry(regs, Some(sel), &modes, evidence);
        let indexed = super::super::regs::regvalid::indexed_geometry(c.opcode);
        let indirect = matches!(c.opcode, op::DRAW_INDEX_INDIRECT | op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDIRECT | op::DRAW_INDIRECT_MULTI);
        let instance = production(shadow.as_deref_mut(), STAGE_SLOT, 0, None, instance_location::<true>(pair, InstanceLocation::Program { indirect }));
        observe_result(instance, evidence);
        if indirect {
            if let Some(&loc) = c.payload.get(2) {
                let result = production(shadow.as_deref_mut(), STAGE_SLOT, 1, Some(u64::from(loc)),
                    instance_location::<true>(pair, InstanceLocation::IndirectPacket(loc)));
                observe_result(result, evidence);
            } else if let Some(visit) = &mut shadow {
                visit.check(STAGE_SLOT, 1, Outcome::Unresolved("indirect_location_word_absent"), None);
            }
        }
        if c.opcode == op::DRAW_INDEX_2 && pair.vertex.fetch.names_instance_id() != Ok(false) {
            if let Some(table) = c.instance_ids.filter(|&table| table != 0) {
                let instance_visit = if regs_proved { shadow.as_deref_mut() } else { None };
                let _ = production(instance_visit, INSTANCE_TABLE, 0, Some(table),
                    self.instance_id_table_admission::<true>(pair, table));
                let _ = self.instance_id_table_checks(pair, table, |name| {
                    evidence.failure(name);
                    Ok(())
                });
                if regs_proved && let Some(visit) = &mut shadow {
                    what_if_range(c, cx, 5, GuestRange { base: table, len: u64::from(c.num_instances) * 4 },
                        4, refusal::MULTI_INSTANCED_IDS_MISALIGNED, refusal::UNRUN_WRITER_READ, visit);
                }
                observe_range(cx, cx.io.arena.submission(at.queue, at.submit), GuestRange { base: table, len: u64::from(c.num_instances) * 4 },
                    4, refusal::MULTI_INSTANCED_IDS_MISALIGNED, refusal::UNRUN_WRITER_READ, evidence);
            }
        }
        let mut pixel_invocation = None;
        let mut state_visit = if regs_proved { shadow.as_deref_mut() } else {
            if let Some(visit) = &mut shadow {
                unknown_draw_state(visit, "draw_state_register_proof_missing");
            }
            None
        };
        let decoded = production(state_visit.as_deref_mut(), DRAW_STATE, 0, None,
            draw_target_state::<true>(regs, sel, &modes));
        match decoded {
            Ok((t, facts)) => {
                let shading = production(state_visit.as_deref_mut(), SAMPLE_SHADING, 0, None,
                    sample_shading_check::<true>(t.raster.per_sample, self.dev.caps()));
                observe_result(shading, evidence);
                if let Some(p) = &pair.pixel {
                    pixel_invocation = Some(targets::pixel_invocation_check::<true>(
                        targets::ctx(regs, 0x2880c), targets::ctx(regs, 0x28b70), &facts, t.color_count() > 0));
                    let pixel = production(state_visit.as_deref_mut(), PIXEL_DRAW, 0, None,
                        targets::ps_draw_of_check::<true>(regs, &facts, &t, p.writes_memory, modes.early_and_late));
                    observe_result(pixel, evidence);
                } else if let Some(visit) = &mut state_visit {
                    visit.check(PIXEL_DRAW, 0, Outcome::NotApplicable("no_pixel_program"), None);
                }
                observe_draw_state(regs, &t, &facts, sel, evidence, state_visit.as_deref_mut(),
                    super::super::drawstate::observed_blend_offer);
                let state = state_of_faces_with::<true>(regs, &t, &facts, sel, indexed, None);
                let state = if matches!(state.value, Err(super::super::drawstate::refusal::POLYGON_FACES)) {
                    state_of_faces_with::<true>(regs, &t, &facts, sel, indexed, Some(super::super::drawstate::FRONT_FACES_ONLY))
                } else {
                    state
                };
                let state = production(state_visit.as_deref_mut(), STATE_DECODE, 0, None, state);
                match state {
                    Ok(state) => {
                        let decision = scissors_empty_check::<true>(&state);
                        let empty = decision.value;
                        if let Some(visit) = &mut state_visit {
                            production_selector(visit, SCISSOR, 0, None, "empty_scissors", decision);
                        }
                        if empty {
                            if let Some(visit) = &mut state_visit {
                                visit.check(FRAMEBUFFER_EXTENT, 0, Outcome::NotApplicable("empty_scissors"), None);
                            }
                            return;
                        }
                        if let Some(extent) = t.attachless {
                            let fit = production(state_visit.as_deref_mut(), FRAMEBUFFER_EXTENT, 0, None,
                                framebuffer_fits_check::<true>(extent, self.dev.max_framebuffer()));
                            if !fit {
                                evidence.failure(targets::refusal::ATTACHLESS_AREA_OVER_DEVICE);
                            }
                        } else if let Some(visit) = &mut state_visit {
                            visit.check(FRAMEBUFFER_EXTENT, 0, Outcome::NotApplicable("attachments_define_extent"), None);
                        }
                    }
                    Err(name) => {
                        if let Some(visit) = &mut state_visit {
                            visit.check(SCISSOR, 0, Outcome::Unresolved("state_decode_refused"), None);
                            visit.check(FRAMEBUFFER_EXTENT, 0, Outcome::Unresolved("state_decode_refused"), None);
                        }
                        evidence.reason(Reason::own(name));
                    }
                }
                if regs_proved {
                    for target in t.colors.iter().flatten() {
                        observe_target(cx, regs, Some(u32::from(target.slot)), None, evidence, shadow.as_deref_mut());
                    }
                    if t.depth.is_some() {
                        let custom = matches!(t.raster.locations, super::super::msaa::Locations::Custom { .. });
                        observe_target(cx, regs, None, Some(custom), evidence, shadow.as_deref_mut());
                    }
                } else {
                    evidence.unevaluated("draw_target_bindings:register_proof");
                }
            }
            Err(name) => {
                if let Some(visit) = &mut state_visit { unknown_draw_state(visit, "decoded_targets_absent"); }
                evidence.failure(name);
                evidence.unevaluated("draw_state:target_decode");
                evidence.unevaluated("draw_attachment_load:target_decode");
                if regs_proved {
                    // fixm4tgt: the decode refused, so native binds no slot; each slot's description is research after that stop.
                    let mut stop = allwhy::NativeStop::after(evidence, name);
                    stop.nested(evidence, |evidence| targets::observe_bound_image_specs(regs, sel, evidence));
                } else {
                    evidence.unevaluated("draw_target_bindings:register_proof");
                }
            }
        }
        let pixel_invoked = pixel_invocation.as_ref().map(|check| check.value);
        if let Some(visit) = &mut shadow {
            match pixel_invocation {
                Some(check) => production_selector(visit, PIXEL_INVOKED, 1, None, "pixel_invoked", check),
                None => visit.check(PIXEL_INVOKED, 1, if pair.pixel.is_none() { Outcome::NotApplicable("no_pixel_program") }
                    else { Outcome::Unresolved("pixel_invocation_targets_unavailable") }, None),
            }
        }
        let sub = cx.io.arena.submission(at.queue, at.submit);
        self.observe_stage_items(cx, sub, &pair.vertex, "vertex", evidence, shadow.as_deref_mut());
        if let Some(p) = &pair.pixel {
            match pixel_invoked {
                Some(true) => self.observe_stage_items(cx, sub, p, "pixel", evidence, shadow),
                Some(false) => {
                    if let Some(visit) = shadow {
                        visit.check(RESOURCE_DESCENDANTS, 1, Outcome::NotApplicable("pixel_stage_not_invoked"), None);
                    }
                }
                None => {
                    if let Some(visit) = shadow {
                        let mut private = allwhy::Evidence::default();
                        visit.assuming("pixel_stage_is_invoked", |visit| {
                            self.observe_stage_items(cx, sub, p, "pixel", &mut private, Some(visit));
                        });
                    }
                    evidence.unevaluated("draw_pixel_resources:pixel_invocation");
                }
            }
        } else if let Some(visit) = shadow {
            visit.check(RESOURCE_DESCENDANTS, 1, Outcome::NotApplicable("no_pixel_program"), None);
        }
    }

    pub(super) fn observe_stage_items(&self, cx: &Ctx<'_>, sub: Option<u32>, io: &StageIo, stage: &str, evidence: &mut allwhy::Evidence, mut shadow: Option<&mut DrawVisit<'_>>) {
        let part = u8::from(stage == "pixel");
        let mut known = true;
        for &(base, len) in &io.reads {
            let r = GuestRange { base, len };
            if let Some(visit) = &mut shadow {
                if let Some(book) = cx.unrun.book() { visit.writer(RANGE_WRITER, part + 3, r, book, refusal::UNRUN_WRITER_READ, cx.io.rec.write_epoch()); }
            }
            if cx.unrun.covers(r) {
                observe_writers(cx, r, refusal::UNRUN_WRITER_READ, evidence);
                known = false;
            }
            let version = production(shadow.as_deref_mut(), STAGE_INPUT, part, Some(base),
                stage_save_hole_check::<true>(cx.io.arena, sub, r));
            if let Some(kind) = version {
                evidence.failure(save_kind_name(kind));
                known = false;
            }
        }
        if !known {
            if let Ok(items) = io.items() {
                for item in io.cpu_items(items) {
                    evidence.unevaluated(format!("draw_{stage}_binding:{item:?}:stage_words"));
                }
            } else {
                evidence.unevaluated(format!("draw_{stage}_bindings:stage_words"));
            }
            if let Some(visit) = shadow {
                let mut private = allwhy::Evidence::default();
                visit.with_tainted_inputs("tainted_stage_descriptor_version", |visit| {
                    self.observe_stage_values(cx, io, stage, &mut private, Some(visit));
                });
            }
            return;
        }
        self.observe_stage_values(cx, io, stage, evidence, shadow);
    }

    fn observe_stage_values(&self, cx: &Ctx<'_>, io: &StageIo, stage: &str, evidence: &mut allwhy::Evidence, mut shadow: Option<&mut DrawVisit<'_>>) {
        let part = u8::from(stage == "pixel");
        if !io.gpu_loads.is_empty() || !io.gpu_res.is_empty() {
            if let Some(visit) = &mut shadow {
                for g in &io.gpu_res {
                    if g.table {
                        let extent = io.table_extent_admission::<true>(g.res);
                        let len = extent.value.as_ref().ok().map(|len| *len as u64);
                        if let Ok(len) = production(Some(visit), STAGE_TABLE_SHAPE, part, len, extent) {
                            what_if_table_selection(visit, part, g.res, len, None);
                        }
                    }
                    let stride = if g.table { 8 } else { g.words.len().max(1) };
                    for (slot, words) in g.words.chunks(stride).enumerate() {
                        let which = ((g.res as u64) << 32) | slot as u64;
                        if words.iter().any(|word| matches!(word, resolve::Src::Chain(_))) {
                            visit.check(STAGE_DYNAMIC, part, Outcome::Unresolved("resolver_chain_words_absent_at_command"), Some(which));
                        } else if g.kind == resolve::Kind::Image && let Ok(words) = <&[_; 8]>::try_from(words) {
                            let raw = words.each_ref().map(|word| match word {
                                resolve::Src::Known(value) => *value,
                                resolve::Src::Chain(_) => unreachable!(),
                            });
                            let mut private = allwhy::Evidence::default();
                            observe_image(cx, &raw, g.written, !g.written || io.is_read(g.res), io.image_uses_of(g.res), &mut private, Some(visit));
                        }
                    }
                }
                if !io.gpu_loads.is_empty() {
                    visit.check(STAGE_DYNAMIC, part, Outcome::Unresolved("shader_scalar_load_device_words_absent_at_command"), None);
                }
            }
            evidence.unevaluated(format!("draw_{stage}_resources:device_selected_words"));
        }
        let decoded = io.items_check::<true>();
        if let Some(visit) = &mut shadow {
            let branch = decoded.branch.expect("stage item predicate was observed");
            let reason = decoded.value.as_ref().err().copied();
            for rule in [STAGE_ITEM, RESOURCE_DESCENDANTS] {
                let row = if rule.id() == STAGE_ITEM.id() { survey_seal::STAGE_ITEMS } else { survey_seal::RESOURCE_DESCENDANTS };
                visit.survey_estimate(row, rule, part, None, reason, matches!(branch, DrawBranch::Accepted(_)));
            }
            // A stage input written by an executed command of the frame: the same decision under the ordered log's answer.
            if let Some(mut evaluation) = wifdraw::stage_t::ordered_resource(visit, survey_seal::RESOURCE_DESCENDANTS, RESOURCE_DESCENDANTS, stage, &io.reads) {
                let _ = io.admit_stage_items(&mut evaluation);
            }
        }
        let decoded = decoded.value;
        let items = match decoded {
            Ok(items) => io.cpu_items(items),
            Err(name) => {
                evidence.failure(name);
                evidence.unevaluated(format!("draw_{stage}_resources:items"));
                return;
            }
        };
        for item in items {
            match item {
                Item::Buffer { res, .. } | Item::Address { res } | Item::Formatted { res } => {
                    let descriptor = capture_decision(shadow.as_deref_mut(), part, Some(res as u64), io.buffer_decision::<true>(res));
                    match descriptor {
                    Ok((r, ..)) if r.len != 0 => {
                        if io.is_read(res) {
                            cx.images.observe_guest_sync_range(cx.io.arena, r, evidence);
                            if let Some(visit) = &mut shadow {
                                // The preflight decision is concrete with either arena bytes
                                // or a known source. Actual recording of an owed copy is separate.
                                if let Some(branch) = cx.images.guest_sync_branch(cx.io.arena, r) {
                                    let reason = match branch {
                                        DrawBranch::Accepted(_) => None,
                                        DrawBranch::Refused(_, name) => Some(name),
                                    };
                                    visit.survey(SurveyPredicate::production(STAGE_GUEST_SYNC, branch), part, Some(r.base), reason, None);
                                    if reason.is_none() && cx.images.guest_sync_owed(cx.io.arena, r) {
                                        visit.check(STAGE_GUEST_SYNC, part,
                                            Outcome::Unresolved("image_to_buffer_sync_not_recorded_at_preflight"), Some(r.base));
                                    }
                                } else {
                                    visit.check(STAGE_GUEST_SYNC, part, Outcome::Unresolved("guest_sync_preflight_unavailable"), Some(r.base));
                                }
                                // The same preflight under its sealed evaluations: the exact facts, then the ordered writer log's
                                // answer for the bytes read.
                                if let Some(mut evaluation) = survey_seal::buffer_image_sync(visit, "nonempty_range") {
                                    cx.images.guest_sync_sealed(&mut evaluation, cx.io.arena, r);
                                }
                                if let Some(mut ordered) = wifdraw::stage_t::ordered_resource(visit, survey_seal::BUFFER_IMAGE_SYNC, STAGE_GUEST_SYNC, stage, &[(r.base, r.len)]) {
                                    cx.images.guest_sync_sealed(&mut ordered, cx.io.arena, r);
                                }
                            }
                        }
                        let located = capture_decision(shadow.as_deref_mut(), part + 3, Some(r.base), draw_range_placement::<true>(cx.io.arena, r));
                        observe_result(located, evidence);
                        if io.is_read(res) {
                            if let Some(visit) = &mut shadow && let Some(book) = cx.unrun.book() {
                                visit.writer(RANGE_WRITER, part + 3, r, book, refusal::UNRUN_WRITER_READ, cx.io.rec.write_epoch());
                            }
                            if cx.unrun.covers(r) {
                                observe_writers(cx, r, refusal::UNRUN_WRITER_READ, evidence);
                            }
                        }
                    }
                    Ok(_) => {
                        let decision = self.empty_buffer::<true>(item);
                        let value = Some(res as u64);
                        if matches!(decision.result, Ok(EmptyBuffer::Address)) {
                            if let Some(visit) = &mut shadow {
                                visit.check(STAGE_EMPTY_BUFFER, part, Outcome::NotApplicable("address_item"), value);
                            }
                        } else {
                            observe_result(capture_decision(shadow.as_deref_mut(), part, value, decision), evidence);
                        }
                    }
                    Err(name) => {
                        evidence.failure(name);
                        evidence.unevaluated(format!("draw_{stage}_buffer:{res}:descriptor"));
                    }
                    }
                }
                Item::Image { res, .. } | Item::StorageImage { res, .. } => {
                    let write = matches!(item, Item::StorageImage { .. });
                    if let Some(visit) = &mut shadow {
                        if write {
                            production(Some(visit), STAGE_STORAGE_STAGE, part, Some(res as u64), storage_stage_supported_check::<true>(if stage == "vertex" { GfxStage::Vertex } else { GfxStage::Pixel }));
                        } else {
                            visit.check(STAGE_STORAGE_STAGE, part, Outcome::NotApplicable("sampled_image"), Some(res as u64));
                        }
                    }
                    if write && stage == "vertex" {
                        evidence.failure(refusal::STORAGE_IMAGE_VERTEX);
                    }
                    let descriptor = io.image_descriptor::<true>(res, write);
                    let raw = production(shadow.as_deref_mut(), STAGE_IMAGE, part, Some(res as u64), descriptor);
                    match raw {
                        Ok(raw) => observe_image(cx, &raw, write, !write || io.is_read(res), io.image_uses_of(res), evidence, shadow.as_deref_mut()),
                        Err(name) => {
                            evidence.failure(name);
                            evidence.unevaluated(format!("draw_{stage}_image:{res}:descriptor"));
                        }
                    }
                }
                Item::ImageTable { res, .. } => {
                    let descriptor = production(shadow.as_deref_mut(), STAGE_TABLE, part, Some(res as u64), io.table_check::<true>(res));
                    match descriptor {
                    Ok(entries) => {
                        let len = entries.len() as u64;
                        let gate = production(shadow.as_deref_mut(), STAGE_TABLE_SHAPE, part, Some(len),
                            io.table_extent_admission::<true>(res));
                        if let Some(visit) = &mut shadow {
                            what_if_table_selection(visit, part, res, entries.len(), None);
                            let mut private = allwhy::Evidence::default();
                            // The descriptor bytes of the stage asked of the ordered writer log once for every slot decision below.
                            let ordered = wifdraw::stage_t::ordered_provenance(visit, STAGE_DYNAMIC, &io.reads);
                            for (i, entry) in entries.iter().enumerate() {
                                let which = ((res as u64) << 32) | i as u64;
                                visit.guarded("table_slot_selected", |visit| {
                                    let uses = io.image_uses_of(res);
                                    let admission = table_entry_admission::<false>(&cx.unrun, &*cx.images, entry.as_ref(), uses.reach, None);
                                    visit.result(STAGE_DYNAMIC, part, &admission.value, Some(which));
                                    // The shader may select any slot: the same admission under the varied slot class and, when an
                                    // executed command wrote the descriptor bytes, under the ordered writer log's answer.
                                    let present = entry.is_some();
                                    let unproven = if present { admission.value.err() } else { None };
                                    if let Some(mut evaluation) = survey_seal::device_selected_slot(visit, present) {
                                        let _ = admit_table_entry(&mut evaluation, present, unproven);
                                    }
                                    if let Some(provenance) = &ordered
                                        && let Some(mut evaluation) = wifdraw::stage_t::ordered_decision(visit, survey_seal::DEVICE_SELECTION, stage, provenance.clone())
                                    {
                                        let _ = admit_table_entry(&mut evaluation, present, unproven);
                                    }
                                    if let Some(entry) = entry {
                                        observe_image(cx, &entry.raw, false, true, uses, &mut private, Some(visit));
                                    }
                                });
                            }
                        }
                        observe_result(gate, evidence);
                        // These entries are selected by the GPU. A bad unused entry is not a command refusal.
                        if !entries.is_empty() {
                            evidence.unevaluated(format!("draw_{stage}_image_table:{res}:selected_entry"));
                        }
                    }
                    Err(name) => {
                        evidence.failure(name);
                        evidence.unevaluated(format!("draw_{stage}_image_table:{res}:rows"));
                    }
                    }
                }
                Item::Sampler { res, .. } | Item::CompareSampler { res, .. } => {
                    let descriptor = production(shadow.as_deref_mut(), STAGE_SAMPLER, part, Some(res as u64), io.sampler_check::<true>(res));
                    match descriptor {
                    Ok(_) => {}
                    Err(name) => {
                        evidence.failure(name);
                        evidence.unevaluated(format!("draw_{stage}_sampler:{res}:descriptor"));
                    }
                    }
                }
                _ => {}
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn observe_bound_program(&self, c: &CommandCtx<'_>, cx: &Ctx<'_>, pair: &StagePair, program: &GraphicsProgram, tgt: &Targets, facts: &DsFacts, state: &EmitState, back: Option<&EmitState>, issue: &Issue, shaders: GraphicsShaders, pops: targets::PopsForm, evidence: &mut allwhy::Evidence, mut shadow: Option<&mut DrawVisit<'_>>) {
        let sub = cx.io.arena.submission(c.queue, c.submit);
        let stage_unproved = |io: &StageIo| io.reads.iter().any(|&(base, len)| {
            let range = GuestRange { base, len };
            cx.unrun.covers(range) || place_save_hole(cx.io.arena, sub, range).is_some()
        });
        if cx.unrun.tainted_now() || stage_unproved(&pair.vertex) || pair.pixel.as_ref().is_some_and(stage_unproved) {
            if let Some(visit) = &mut shadow { visit.check(STAGE_BIND, 0, Outcome::Unresolved("strict_bound_program_inputs_unproved"), None); }
            evidence.unevaluated("draw_bindings:strict_stage_inputs");
            return;
        }
        state.observe_validation(self.dev.caps(), shaders, |name| evidence.failure(name));
        if let Some(back) = back {
            back.observe_validation(self.dev.caps(), shaders, |name| evidence.failure(name));
        }
        let pixel = production(shadow.as_deref_mut(), STAGE_BIND, 2, None,
            program_binding_check::<true>(program, ProgramBinding::Pixel(pair)));
        observe_result(pixel, evidence);
        match resolver_jobs(pair, issue, c.regs) {
            Ok(jobs) => {
                if let Some(visit) = &mut shadow {
                    production(Some(visit), DRAW_RESOLVE_JOBS, 0, Some(jobs as u64), resolver_jobs_fit_check::<true>(jobs));
                    if jobs == 0 {
                        visit.check(DRAW_RESOLVE_RING, 0, Outcome::NotApplicable("no_resolver_jobs"), None);
                    } else {
                        production(Some(visit), DRAW_RESOLVE_RING, 0, None, resolver_ring_present_check::<true>(cx.ring));
                    }
                }
                if !resolver_jobs_fit(jobs) { evidence.failure(resolve::refusal::TOO_MANY); }
                if jobs != 0 && !resolver_ring_present(cx.ring) { evidence.failure(resolve::refusal::NO_RING); }
            }
            Err(name) => {
                if let Some(visit) = &mut shadow {
                    for rule in [DRAW_RESOLVE_JOBS, DRAW_RESOLVE_RING] {
                        visit.named(rule, 0, Outcome::Unresolved("resolver_job_count_unproved"), None, name);
                    }
                }
                evidence.failure(name);
            }
        }
        for (kind, io) in [(GfxStage::Vertex, Some(&pair.vertex)), (GfxStage::Pixel, pair.pixel.as_ref())] {
            let Some(io) = io else { continue };
            let part = u8::from(kind == GfxStage::Pixel);
            let ps = if kind == GfxStage::Pixel {
                match targets::ps_draw_of(c.regs, facts, tgt, io.writes_memory, crate::gpu::offer_modes::current().early_and_late) {
                    Ok(ps) if ps.no_stage => continue,
                    Ok(ps) => Some(ps.order),
                    Err(name) => {
                        if let Some(visit) = &mut shadow { visit.named(PIXEL_STORAGE, part, Outcome::Unresolved("pixel_test_order_input_unavailable"), None, name); }
                        evidence.failure(name);
                        evidence.unevaluated("pixel_storage_test_order:shader_memory_writes");
                        None
                    }
                }
            } else {
                None
            };
            let items = io.items();
            match items {
                Ok(items) => {
                    let binding = production(shadow.as_deref_mut(), STAGE_BIND, part, None, program_binding_check::<true>(program, ProgramBinding::Resources(kind, &items)));
                    observe_result(binding, evidence);
                    if items.iter().any(|item| matches!(item, Item::StorageImage { .. })) || stores_gpu_image(io) {
                        if !storage_stage_supported(kind) {
                            evidence.failure(refusal::STORAGE_IMAGE_VERTEX);
                        } else {
                            let decision = pixel_storage_admission::<true>(c.regs, tgt, program.ps_early_tests, ps);
                            if decision.value.is_err() || ps.is_some() {
                                let _ = production(shadow.as_deref_mut(), PIXEL_STORAGE, part, None, decision);
                            } else if io.writes_memory.is_none() && c.regs.proven_addr(targets::DB_SHADER_CONTROL) && c.regs.proven_addr(0x28800)
                                && let Some(visit) = &mut shadow
                            {
                                let pass_bits = pixel_storage_partition(visit, c.regs, tgt, program.ps_early_tests, crate::gpu::offer_modes::current().early_and_late);
                                visit.check(PIXEL_STORAGE, part, Outcome::Finite { encodings: 2, pass_bits }, None);
                            }
                            let _ = pixel_storage_checks(c.regs, tgt, program.ps_early_tests, ps, |name| {
                                evidence.failure(name);
                                Ok(())
                            });
                        }
                    }
                    self.observe_samplers(cx, io, program.bindless, io.cpu_items(items), part, evidence, shadow.as_deref_mut());
                }
                Err(name) => {
                    if let Some(visit) = &mut shadow { visit.named(STAGE_BIND, part, Outcome::Unresolved("stage_binding_items_unavailable"), None, name); }
                    evidence.failure(name);
                }
            }
        }
        if let Some(p) = &pair.pixel {
            let shader = targets::ctx(c.regs, targets::DB_SHADER_CONTROL);
            let modes = crate::gpu::offer_modes::current();
            if let Some(writes) = p.writes_memory {
                let compatible = production(shadow.as_deref_mut(), PIXEL_TESTS, 1, None,
                    stored_tests_match_check::<true>(program, shader, writes, modes.early_and_late));
                if !compatible {
                    evidence.failure(targets::refusal::PS_SHADER_CONTROL_DIFFERS);
                }
            } else {
                if let Some(visit) = &mut shadow {
                    // Missing stage analysis leaves only the memory-write bit
                    // unknown. The program, SGPR state and offered mode stay fixed.
                    let outcome = if c.regs.proven_addr(targets::DB_SHADER_CONTROL) {
                        let passes = pixel_test_partition(visit, program, shader, modes.early_and_late);
                        Outcome::Finite { encodings: 2, pass_bits: passes }
                    } else {
                        Outcome::Unresolved("pixel_memory_writes_and_shader_control_unavailable")
                    };
                    visit.check(PIXEL_TESTS, 1, outcome, None);
                }
                evidence.unevaluated("pixel_test_order:shader_memory_writes");
            }
            let same_pops = production(shadow.as_deref_mut(), PIXEL_POPS, 1, None,
                stored_pops_match_check::<true>(program, pops));
            if !same_pops {
                evidence.failure(targets::refusal::PS_SHADER_CONTROL_DIFFERS);
            }
            let delivery = targets::pops_delivery_check::<false>(c.regs, program.pops_delivery_mask).value;
            if let Some(visit) = &mut shadow {
                visit.result(PIXEL_POPS_PROOF, 1, &delivery, None);
                if program.pops_delivery_mask != 0 && !c.regs.proven_addr(targets::PA_SC_SHADER_CONTROL) {
                    missing_pops_delivery(visit, program.pops_delivery_mask);
                }
            }
            observe_result(delivery, evidence);
        }
        if pair.pixel_off.is_none() {
            let bound: [Option<vk::Format>; 8] = std::array::from_fn(|i| tgt.colors[i].map(|c| c.format));
            let compatible = production(shadow.as_deref_mut(), MRT_CLASSES, 1, None, program_mrt_classes::<true>(program, &bound));
            if let Err(name) = compatible {
                evidence.failure(name);
            }
        }
    }

    pub(super) fn observe_samplers(&self, cx: &Ctx<'_>, io: &StageIo, bindless: bool, items: Vec<Item>, part: u8, evidence: &mut allwhy::Evidence, mut shadow: Option<&mut DrawVisit<'_>>) {
        for item in items {
            let res = match item {
                Item::Sampler { res, .. } | Item::CompareSampler { res, .. } => res,
                _ => continue,
            };
            let compare = matches!(item, Item::CompareSampler { .. });
            let decoded = production(shadow.as_deref_mut(), STAGE_SAMPLER, part, Some(res as u64), io.sampler_check::<true>(res));
            let words = match decoded {
                Ok(words) => words,
                Err(name) => { evidence.failure(name); continue; }
            };
            let check = |uses, evidence: &mut allwhy::Evidence, shadow: Option<&mut DrawVisit<'_>>| {
                let branch = shadow.and_then(|visit| {
                    let Some(branch) = cx.images.survey_sampler_branch(&words, compare, uses) else {
                        visit.check(STAGE_SAMPLER_SPEC, part, Outcome::Unresolved("sampler_device_offer_unavailable"), Some(res as u64));
                        return None;
                    };
                    let reason = match branch {
                        DrawBranch::Accepted(_) => None,
                        DrawBranch::Refused(_, name) => Some(name),
                    };
                    visit.survey_estimate(survey_seal::SAMPLER_SPEC, STAGE_SAMPLER_SPEC, part,
                        Some(res as u64), reason, matches!(branch, DrawBranch::Accepted(_)));
                    Some(branch)
                });
                if let Some(branch) = branch {
                    if let DrawBranch::Refused(_, name) = branch {
                        evidence.failure(name);
                    }
                } else if let Some(name) = cx.images.survey_sampler_compare(&words, compare, uses) {
                    evidence.failure(name);
                }
            };
            if io.paired(bindless, res) {
                for pair in io.pairs.iter().filter(|p| p.smp == res) {
                    let uses = production(shadow.as_deref_mut(), STAGE_SAMPLER_USE, part, Some(res as u64), io.sampler_use::<true>(SamplerUse::Pair(pair))).map(SamplerUses::pair);
                    match uses {
                        Ok(uses) => {
                            for (_, row) in uses { check(row, evidence, shadow.as_deref_mut()); }
                        }
                        Err(name) => {
                            // A failed pair's dependencies do not prevent another independent pair from being decoded.
                            evidence.failure(name);
                        }
                    }
                }
            } else {
                let uses = production(shadow.as_deref_mut(), STAGE_SAMPLER_USE, part, Some(res as u64), io.sampler_use::<true>(SamplerUse::Single { smp: res, bindless })).map(SamplerUses::single);
                match uses {
                    Ok(uses) => check(uses, evidence, shadow.as_deref_mut()),
                    Err(name) => evidence.failure(name),
                }
            }
        }
    }

    pub(super) fn observe_depth_load(&self, cx: &Ctx<'_>, regs: &Regs, reads: &reads::Reads, rect: Option<reads::Rect>, evidence: &mut allwhy::Evidence) {
        let group = self.group.as_ref().expect("a group is open");
        let Some(rect) = rect else {
            if reads.depth.is_some() || reads.stencil.is_some() {
                evidence.unevaluated("draw_attachment_load:depth_read_rectangle");
            }
            return;
        };
        if let Some(surface) = &group.depth {
            let layers = group.targets.depth.map_or((0, 1), |target| (target.slices.0, target.slices.1 - target.slices.0 + 1));
            for (why, plane) in [(reads.depth, reads::Plane::Depth), (reads.stencil, reads::Plane::Stencil)] {
                if why.is_some() && plane == reads::Plane::Depth {
                    for layer in layers.0..layers.0.saturating_add(layers.1) {
                        cx.images.observe_attachment_history(surface, group.targets.depth.map_or(0, |target| target.mip), layer, rect_to_taint(rect), evidence);
                    }
                }
                if why.is_none() || self.wrote.covers(surface.base, plane, reads::view_word(regs, plane, 0), rect) {
                    continue;
                }
                let stencil = plane == reads::Plane::Stencil;
                let names = reads::plane_names(cx.images.depth_start_holes(surface.base, layers, stencil).into_iter().map(|h| h.name), stencil);
                for name in names {
                    evidence.failure(name);
                }
            }
        }
    }

    pub(super) fn what_if_depth_load(&self, cx: &Ctx<'_>, regs: &Regs, reads: &reads::Reads, rect: Option<reads::Rect>, visit: &mut DrawVisit<'_>) {
        let group = self.group.as_ref().expect("a group is open");
        let depth_clear = group.depth_clear.as_ref().map(|clear| clear.load());
        for (part, why, plane) in [(0, reads.depth, reads::Plane::Depth), (1, reads.stencil, reads::Plane::Stencil)] {
            let stencil = plane == reads::Plane::Stencil;
            let clear = depth_clear.is_some_and(|load| if stencil { load.stencil.is_some() } else { load.depth.is_some() });
            if why.is_none() || clear {
                visit.check(DEPTH_LOAD, part, Outcome::NotApplicable("plane_clear_or_unread"), None);
                continue;
            }
            let Some(surface) = group.depth else {
                visit.check(DEPTH_LOAD, part, Outcome::NotApplicable("no_depth_attachment"), None);
                continue;
            };
            let layers = group.targets.depth.map_or((0, 1), |t| (t.slices.0, t.slices.1 - t.slices.0 + 1));
            let names = reads::plane_names(cx.images.depth_start_holes(surface.base, layers, stencil).into_iter().map(|h| h.name), stencil);
            let cover = rect.map(|rect| self.wrote.covers(surface.base, plane, reads::view_word(regs, plane, 0), rect));
            if names.is_empty() || cover.is_some() {
                let readable = depth_plane_load_proved(names.is_empty(), || cover == Some(true));
                visit.check(DEPTH_LOAD, part, Outcome::Exact(readable), Some(surface.base));
            } else {
                visit.check(DEPTH_LOAD, part, Outcome::Unresolved("depth_load_rectangle_absent"), Some(surface.base));
            }
            if cover == Some(false) && names.iter().all(|n| n == "read_before_write")
                && !names.is_empty() && let Some(rect) = rect
            {
                depth_writer_partition(
                    visit, surface.base, plane, reads::view_word(regs, plane, 0), rect,
                );
                visit.check(DEPTH_LOAD, part, Outcome::DrawDomain(Domain::DepthWriterCover), Some(surface.base));
            }
        }
    }
}

const RESOLVE_RECORDING_EXTENT: DrawRule = DrawRule::new(
    "draw.resolve.recording_extent", refusal::RESOLVE_EXTENT_OVER_DEVICE_LIMIT,
    "VUID-VkRenderingInfo-pNext-07815 and VUID-VkRenderingInfo-pNext-07816",
);

pub(super) fn record_resolve_extent((width, height): (u32, u32), result: &Result<(), &'static str>, visit: &mut DrawVisit<'_>) {
    let extent = (u64::from(width) << 32) | u64::from(height);
    visit.result(RESOLVE_RECORDING_EXTENT, 0, result, Some(extent));
}

const RESOLVE_UNREACHED: DrawRule = DrawRule::new(
    "draw.resolve.unreached_environment", "-", "Vulkan VkRenderingInfo and native recording",
);

pub(super) fn what_if_unreached_resolve_operations(visit: &mut DrawVisit<'_>, from: u8, cause: &'static str) {
    for (part, operation) in [(0, "resolve_image_use_result_absent"),
        (1, "resolve_command_buffer_result_absent"), (2, "resolve_begin_pass_result_absent")]
    {
        if part >= from {
            visit.guarded(cause, |visit| visit.check(RESOLVE_UNREACHED, part, Outcome::Unresolved(operation), None));
        }
    }
}

fn observe_result<T>(result: Result<T, &'static str>, evidence: &mut allwhy::Evidence) {
    if let Err(name) = result { evidence.failure(name); }
}

fn observe_target(cx: &Ctx<'_>, regs: &Regs, slot: Option<u32>, locations: Option<bool>, evidence: &mut allwhy::Evidence, shadow: Option<&mut DrawVisit<'_>>) {
    if let Some(visit) = shadow {
        cx.images.observe_target_what_if(&cx.io, regs, slot, locations, evidence, visit);
    } else {
        cx.images.observe_target(&cx.io, regs, slot, locations, evidence);
    }
}

// rdna::translate::mem::table_entry shifts the u32 byte offset right by five,
// then tests the resulting ordinal against the full bound row length.
pub(super) fn what_if_table_selection(
    visit: &mut DrawVisit<'_>, part: u8, res: usize, entries: usize, byte_offset: Option<u32>,
) {
    if entries > tr::IMAGE_TABLE_MAX as usize {
        visit.check(STAGE_TABLE_SELECTION, part, Outcome::NotApplicable("table_extent_refused"), Some(res as u64));
        return;
    }
    let entries = entries as u32;
    let refusal = super::super::ring::IMAGE_TABLE_INDEX_OUT_OF_RANGE;
    let evaluate = |offset| match tr::image_table_index_branch(offset, entries) {
        tr::ImageTableIndexBranch::BelowCount => DrawBranch::Accepted(DrawGate::ImageTableIndex),
        tr::ImageTableIndexBranch::AtOrAboveCount => DrawBranch::Refused(DrawGate::ImageTableIndex, refusal),
    };
    if let Some(offset) = byte_offset {
        visit.survey(SurveyPredicate::from_branch(evaluate(offset)), part, Some(u64::from(offset)), Some(refusal), None);
        return;
    }

    // For every u32 byte offset, offset >> 5 is below entries exactly for
    // offsets in [0, entries * 32). entries is capped by IMAGE_TABLE_MAX,
    // so multiplication fits and the upper class always exists. Within
    // each nonempty class the production unsigned comparison is constant.
    let boundary = entries * 32;
    let mut partition = |offset, class| {
        if let Some(mut evaluation) = visit.resource_evaluation(
            survey_seal::IMAGE_TABLE_INDEX, "unknown_table_offset", class,
            rdna::seal::Provenance::Varied {
                domain: "32-byte unsigned byte offsets below and at or above the bound table length",
                representative: class,
                preserved: "shader stage and resource, bound table and exact extent",
            }, (u64::from(part) << 32) | res as u64, 0, STAGE_TABLE_SELECTION.id(),
        ) {
            if tr::admit_image_table_index(&mut evaluation, offset, entries) {
                DrawBranch::Accepted(DrawGate::ImageTableIndex)
            } else {
                DrawBranch::Refused(DrawGate::ImageTableIndex, refusal)
            }
        } else {
            evaluate(offset)
        }
    };
    let below = (boundary != 0).then(|| partition(boundary - 1, "inside"));
    let at_or_above = partition(boundary, "outside");
    visit.table_index_partition(STAGE_TABLE_SELECTION, part, res as u64, entries, refusal, below, at_or_above);
}

fn what_if_zero(visit: &mut DrawVisit<'_>, count: Option<u32>) {
    if let Some(count) = count {
        visit.check(ZERO_WORK, 0, Outcome::Selector { taken: zero_draw_count(count), route: "zero_work" }, Some(u64::from(count)));
    } else {
        let mut probe = |count, class| {
            if let Some(mut evaluation) = visit.packet_field_evaluation(ZERO_WORK, 0, "packet_count", class) {
                admit_packet_zero_work(&mut evaluation, count)
            } else {
                zero_draw_count(count)
            }
        };
        let zero = probe(0, "zero");
        let nonzero = probe(1, "nonzero");
        visit.check(ZERO_WORK, 0, if zero && !nonzero { Outcome::ZeroDepends } else { Outcome::Unresolved("packet_count_partition_changed") }, None);
    }
}

fn what_if_sgpr(visit: &mut DrawVisit<'_>, loc: Option<u32>, instance: bool) {
    let part = u8::from(instance);
    if let Some(loc) = loc {
        let pass = admit_packet_sgpr_location(&mut rdna::seal::Evaluation::off(), loc, instance);
        visit.check(INDIRECT_SGPR, part, Outcome::Exact(pass), Some(u64::from(loc)));
        return;
    }
    let cases = [(0, "zero", true), (1, "invalid_low", false), (GS_USER_DATA, "first_sgpr", true),
        (GS_USER_DATA + 31, "last_sgpr", true), (GS_USER_DATA + 32, "invalid_high", false)];
    let mut agrees = true;
    for (word, class, expected) in cases.into_iter().take(if instance { 5 } else { 2 }) {
        let pass = if let Some(mut evaluation) = visit.packet_field_evaluation(INDIRECT_SGPR, part, "sgpr_word", class) {
            admit_packet_sgpr_location(&mut evaluation, word, instance)
        } else {
            admit_packet_sgpr_location(&mut rdna::seal::Evaluation::off(), word, instance)
        };
        agrees &= pass == expected;
    }
    let outcome = if !agrees { Outcome::Unresolved("sgpr_location_partition_changed") }
        else if instance { Outcome::DrawDomain(Domain::ZeroOrRange { first: GS_USER_DATA, last: GS_USER_DATA + 31 }) }
        else { Outcome::MaskEqual { mask: u32::MAX, expected: 0 } };
    visit.check(INDIRECT_SGPR, part, outcome, None);
}

fn what_if_indirect_capacity(visit: &mut DrawVisit<'_>, max: u32) -> Outcome {
    let limit = max.max(1);
    let mut agrees = true;
    // The reported device limit is the sole cutoff for a u32 packet count.
    // A u32::MAX limit has no feasible above-limit class for that report.
    for (count, class, fits) in [(Some(limit), "limit_or_less", true), (limit.checked_add(1), "above_limit", false)] {
        let Some(count) = count else { continue };
        let passed = if let Some(mut evaluation) = visit.packet_field_evaluation(INDIRECT_COUNT, 0, "offered_capacity", class) {
            admit_indirect_capacity(&mut evaluation, count, max)
        } else {
            indirect_count_fits(count, max)
        };
        agrees &= passed == fits;
    }
    if agrees { Outcome::Interval { pass_through: limit } }
    else { Outcome::Unresolved("indirect_device_capacity_partition_changed") }
}

fn what_if_stride(visit: &mut DrawVisit<'_>, record: u64) {
    let min = record as u32;
    let scenario = if record == 20 { "indexed_record" } else { "nonindexed_record" };
    let mut agrees = true;
    for (stride, class, expected) in [(min - 4, "short", false), (min, "aligned", true), (min + 1, "unaligned", false)] {
        let pass = if let Some(mut evaluation) = visit.packet_field_evaluation(INDIRECT_STRIDE, 0, scenario, class) {
            admit_packet_stride(&mut evaluation, stride, record)
        } else {
            indirect_stride_ok(stride, record)
        };
        agrees &= pass == expected;
    }
    let outcome = if agrees { Outcome::DrawDomain(Domain::Stride { min }) } else { Outcome::Unresolved("indirect_stride_partition_changed") };
    visit.check(INDIRECT_STRIDE, 0, outcome, None);
}

#[cfg(test)]
pub(in crate::gpu::native_frame) fn seal_packet_partition_fixtures() -> rdna::seal::WitnessBatch {
    let mut scope = allwhy::what_if::Scope::seal_fixture();
    let at = At { queue: 0, submit: 1, seq: 2, packet: 0x20 };
    let mut visit = DrawVisit { at, scope: &mut scope };
    for (opcode, supported) in [(op::DRAW_INDEX_AUTO, true), (op::DRAW_INDEX_2, true), (0, false)] {
        let mut evaluation = visit.draw_opcode_evaluation().unwrap();
        assert_eq!(admit_opcode(&mut evaluation, opcode), supported);
    }
    assert_eq!(what_if_indirect_capacity(&mut visit, 1), Outcome::Interval { pass_through: 1 });
    assert_eq!(what_if_indirect_capacity(&mut visit, u32::MAX), Outcome::Interval { pass_through: u32::MAX });
    for width in [2, 4] {
        assert_eq!(missing_restart_word(&mut visit, width, false), Outcome::MaskEqual { mask: restart_value(width), expected: restart_value(width) });
    }
    what_if_zero(&mut visit, None);
    what_if_sgpr(&mut visit, None, false);
    what_if_sgpr(&mut visit, None, true);
    for (part, mask) in [INDIRECT_DRAW_INDEX_LOC, INDIRECT_START_INDEX_ENABLE, INDIRECT_DRAW_INDEX_ENABLE, INDIRECT_USE_VGPRS].into_iter().enumerate() {
        capture_mask(&mut visit, INDIRECT_FLAGS, part as u8, None, mask, None);
    }
    assert_eq!(geometry_mode_partition(&mut visit), 3);
    for part in [0, 1] {
        for entries in [0, 1, tr::IMAGE_TABLE_LEN, tr::IMAGE_TABLE_MAX] {
            what_if_table_selection(&mut visit, part, 0, entries as usize, None);
        }
    }
    assert_eq!(index_type_partition(&mut visit), 3);
    missing_count_delivery(&mut visit);
    missing_set_base_delivery(&mut visit);
    missing_pops_delivery(&mut visit, rdna::translate::pops::WAVE_DELIVERY);
    for width in [2, 4] {
        alignment_partition(&mut visit, INDEX_BASE_ALIGN, 0, width);
        alignment_partition(&mut visit, RANGE_ALIGN, 0, width);
        index_offset_partition(u64::MAX & !(width - 1), width, &mut visit);
        index_base_partition(1, width, &mut visit);
    }
    for part in [1, 2, 5] {
        alignment_partition(&mut visit, RANGE_ALIGN, part, 4);
    }
    indirect_address_partition(u64::MAX - 7, &mut visit);
    // The route's two branches are selected separately by the register proof.
    for mode in 0..8 {
        let mut evaluation = visit.packet_range_evaluation("draw.color_route", "cb_route").unwrap();
        assert_eq!(admit_cb_resolve_mode(&mut evaluation, mode), mode == targets::CB_MODE_RESOLVE);
    }
    capture_mask(&mut visit, INDIRECT_COUNT_ALIGN, 0, None, INDIRECT_COUNT_ALIGNMENT, None);
    for indexed in [false, true] { what_if_stride(&mut visit, record_bytes(indexed)); }
    for (max, offset, count, class, ok) in [(3, 2, 1, "within", true), (u32::MAX, u32::MAX, 1, "past", false)] {
        let mut evaluation = visit.packet_field_evaluation(INDEX_MAX, 0, "indexed_span", class).unwrap();
        assert_eq!(admit_packet_index_extent(&mut evaluation, max, offset, count), ok);
    }
    scope.take_sealed()
}

pub(super) fn saved_indirect_record_version<'a>(
    visit: &mut DrawVisit<'_>, arena: &'a dyn super::super::issue::seam::Arena, sub: Option<u32>,
    range: GuestRange, ordinal: u32, scenario: &'static str, provenance: rdna::seal::Provenance,
) -> Option<&'a str> {
    if let Some(mut evaluation) = visit.resource_evaluation(survey_seal::INDIRECT_SAVED_VERSION,
        scenario, "placed_record", provenance, u64::from(ordinal), 0, INDIRECT_RECORD_VERSION.id())
    {
        admit_saved_range(&mut evaluation, arena, sub, range)
    } else {
        place_save_hole_check::<false>(arena, sub, range).value
    }
}

#[derive(Clone, Copy, Default)]
struct ArgumentWord {
    exact: Option<u32>,
    // Run-all may consume the saved bytes in place of a refused writer's output.
    // Do not substitute these for device-written bytes or an unexecuted CPU page version.
    tainted: Option<u32>,
}

fn read_argument_word(cx: &Ctx<'_>, sub: Option<u32>, base: u64) -> ArgumentWord {
    let unavailable = ArgumentWord::default();
    if base & 3 != 0 || base.checked_add(4).is_none() { return unavailable; }
    let range = GuestRange { base, len: 4 };
    let arena = cx.io.arena;
    if arena.gpu_written(range) || cx.images.guest_sync_owed(arena, range) {
        return unavailable;
    }
    let word = match arena.save_hole(range) {
        Some(kind) => super::super::guest::rewrote_version(arena, sub, range, kind),
        None => arena.what_if_word(base),
    };
    if cx.unrun.covers(range) {
        ArgumentWord { exact: None, tainted: word }
    } else {
        ArgumentWord { exact: word, tainted: None }
    }
}

/// Visit each ordinal overlapping candidate guest bytes once. Gaps share a
/// symbolic interval and cost one visit, even for a u32::MAX packet count.
pub(super) fn walk_argument_array(
    arena: &dyn super::super::issue::seam::Arena,
    base: u64,
    stride: u64,
    record: u64,
    count: u32,
    mut visit: impl FnMut(u32, u32, Option<u64>),
) {
    let byte_end = base.saturating_add(u64::from(count - 1) * stride + record);
    // A record can straddle a gap. Use byte spans to find candidate ordinals,
    // then read each candidate's individual words on their own merits.
    let mut next = 0;
    let mut cursor = base;
    while next < count {
        let Some((lo, hi)) = arena.what_if_next_span(cursor, byte_end) else { break };
        let first = ((lo - base).saturating_sub(record - 1)).div_ceil(stride).max(u64::from(next));
        let end = (hi - base).div_ceil(stride).min(u64::from(count));
        if first < end {
            let first = first as u32;
            let end = end as u32;
            if next < first {
                visit(next, first, None);
            }
            for i in first..end {
                visit(i, i + 1, base.checked_add(u64::from(i) * stride));
            }
            next = end;
        }
        cursor = hi;
    }
    if next < count {
        visit(next, count, None);
    }
}

fn visit_indirect_record(visit: &mut DrawVisit<'_>, indexed: bool, slot: Option<u32>, limit: u32, raw: [ArgumentWord; 5]) {
    use rdna::kernels::{DrawArgField, draw_arg_index_end, evaluate_draw_arg_index};
    let first = raw[2];
    let vertex = if indexed { raw[3] } else { first };
    let instance = if indexed { raw[4] } else { raw[3] };
    visit_argument_zero(visit, INDIRECT_RECORD_VERTEX, vertex, DrawArgField::Vertex);
    let instance_zero = |visit: &mut DrawVisit<'_>| {
        visit_argument_zero(visit, INDIRECT_RECORD_INSTANCE, instance, DrawArgField::Instance);
    };
    match slot {
        Some(0) => instance_zero(visit),
        Some(loc) if indirect_start_loc(loc) => visit.check(INDIRECT_RECORD_INSTANCE, 0, Outcome::NotApplicable("packet_names_start_instance_slot"), None),
        Some(_) => visit.check(INDIRECT_RECORD_INSTANCE, 0, Outcome::NotApplicable("invalid_packet_start_instance_slot"), None),
        None => visit.guarded("start_instance_location=0", instance_zero),
    }
    if indexed {
        let count = raw[0];
        let pack = |first, count| (u64::from(first) << 32) | u64::from(count);
        if let Some((first, count)) = first.exact.zip(count.exact) {
            visit.argument_check(INDIRECT_RECORD_INDEX, pack(first, count), draw_arg_index_end(first, count, limit), false);
        } else {
            // When count is zero the resolver does not index at all.
            // On the nonzero class, the widened sum is monotone; use
            // the extrema with every known operand fixed.
            let candidates = [
                count.exact.is_none().then_some((first.exact.unwrap_or(0), 0)),
                Some((first.exact.unwrap_or(0), count.exact.unwrap_or(1))),
                Some((first.exact.unwrap_or(u32::MAX), count.exact.unwrap_or(u32::MAX))),
            ];
            let mut agrees = true;
            for (start, length) in candidates.into_iter().flatten() {
                let within = u64::from(start) + u64::from(length) <= u64::from(limit);
                let class = if length == 0 { "zero_index_count" }
                    else if within { "within_index_limit" } else { "past_index_limit" };
                let checked = if let Some(mut evaluation) = visit.argument_evaluation(DrawArgField::IndexEnd, class) {
                    evaluate_draw_arg_index(&mut evaluation, start, length, limit)
                } else {
                    draw_arg_index_end(start, length, limit)
                };
                agrees &= checked.passed() == (length == 0 || within);
            }
            let outcome = if agrees {
                Outcome::DrawDomain(Domain::IndirectIndexEnd { limit, first: first.exact, count: count.exact })
            } else {
                Outcome::Unresolved("indirect_index_partition_disagrees_with_native_predicate")
            };
            visit.check(INDIRECT_RECORD_INDEX, 0, outcome, None);
            if let Some((first, count)) = first.exact.or(first.tainted).zip(count.exact.or(count.tainted)) {
                visit.argument_check(INDIRECT_RECORD_INDEX, pack(first, count), draw_arg_index_end(first, count, limit), true);
            }
        }
    } else {
        visit.check(INDIRECT_RECORD_INDEX, 0, Outcome::NotApplicable("nonindexed_record"), None);
    }
}

fn visit_argument_zero(visit: &mut DrawVisit<'_>, rule: DrawRule, word: ArgumentWord, field: rdna::kernels::DrawArgField) {
    use rdna::kernels::evaluate_draw_arg_word;
    let predicate = |word| evaluate_draw_arg_word(&mut rdna::seal::Evaluation::off(), field, true, word);
    if let Some(word) = word.exact {
        visit.argument_check(rule, u64::from(word), predicate(word), false);
    } else {
        // Zero and nonzero are exhaustive when the packet requires a zero word.
        let mut probe = |word, class| {
            if let Some(mut evaluation) = visit.argument_evaluation(field, class) {
                evaluate_draw_arg_word(&mut evaluation, field, true, word).passed()
            } else {
                predicate(word).passed()
            }
        };
        let accepts_zero = probe(0, "zero_word");
        let refuses_nonzero = !probe(1, "nonzero_word");
        let outcome = if accepts_zero && refuses_nonzero { wifdraw::mask(None, u32::MAX, 0) }
            else { Outcome::Unresolved("indirect_word_partition_disagrees_with_native_predicate") };
        visit.check(rule, 0, outcome, None);
        if let Some(word) = word.tainted {
            visit.argument_check(rule, u64::from(word), predicate(word), true);
        }
    }
}

#[cfg(test)]
pub(in crate::gpu::native_frame) fn seal_argument_fixtures() -> rdna::seal::WitnessBatch {
    let mut scope = allwhy::what_if::Scope::seal_fixture();
    let at = At { queue: 0, submit: 1, seq: 1, packet: 0x20 };
    let mut visit = DrawVisit { at, scope: &mut scope };
    visit_indirect_record(&mut visit, true, Some(0), 1, [ArgumentWord::default(); 5]);
    let batch = scope.take_sealed();
    let mut outcomes = batch.events().map(|(event, _, input)| (input.class, event.outcome())).collect::<Vec<_>>();
    outcomes.sort_unstable();
    use rdna::seal::Outcome::{Fail, Pass};
    assert_eq!(outcomes, [
        ("nonzero_word", Fail), ("nonzero_word", Fail), ("past_index_limit", Fail),
        ("within_index_limit", Pass), ("zero_index_count", Pass), ("zero_word", Pass), ("zero_word", Pass),
    ]);
    batch
}

pub(super) fn depth_writer_partition(visit: &mut DrawVisit<'_>, base: u64, plane: reads::Plane, view: u32, rect: reads::Rect) {
    // Known earlier writes cannot cover this well-defined read. The absent
    // writer can provide a covering write in this same plane and view, or
    // leave at least one requested pixel unproved. The native book tests
    // both hypotheses with all surface, plane, and view operands fixed.
    let empty = reads::Wrote::default();
    let mut full = reads::Wrote::default();
    full.add(base, plane, view, rect);
    for (book, class) in [(&empty, "uncovered"), (&full, "covered")] {
        if let Some(mut evaluation) = visit.depth_writer_evaluation(plane == reads::Plane::Stencil, class) {
            admit_depth_load(&mut evaluation, false, || book.covers(base, plane, view, rect));
        }
    }
}

pub(super) fn pixel_storage_partition(
    visit: &mut DrawVisit<'_>, regs: &Regs, tgt: &Targets, early: bool, offered: bool,
) -> u64 {
    let shader = targets::ctx(regs, targets::DB_SHADER_CONTROL);
    let mut pass = 0;
    for (writes, class) in [(false, "no_memory_write"), (true, "memory_write")] {
        let order = Some(targets::ps_order(shader, writes, offered));
        let result = if let Some(mut evaluation) = visit.varied_draw_evaluation("draw.program.pixel_storage_order", class, u64::from(offered)) {
            admit_pixel_storage(&mut evaluation, regs, tgt, early, order)
        } else {
            pixel_storage_admission::<false>(regs, tgt, early, order).value
        };
        pass |= u64::from(result.is_ok()) << u32::from(writes);
    }
    pass
}

pub(super) fn pixel_test_partition(visit: &mut DrawVisit<'_>, program: &GraphicsProgram, shader: u32, early_and_late: bool) -> u64 {
    let mut bits = 0;
    for (writes, class) in [(false, "no_memory_write"), (true, "memory_write")] {
        let matches = if let Some(mut evaluation) = visit.varied_draw_evaluation("draw.program.pixel_tests_declaration", class, u64::from(early_and_late)) {
            admit_tests_declaration(&mut evaluation, program, shader, writes, early_and_late)
        } else {
            stored_tests_match(program, shader, writes, early_and_late)
        };
        bits |= u64::from(matches) << u32::from(writes);
    }
    bits
}

fn missing_pops_delivery(visit: &mut DrawVisit<'_>, required: u32) {
    // PA_SC_SHADER_CONTROL was not delivered in this snapshot. All required
    // bits set are one class, and any required bit missing is the other.
    // Known other operands of the draw and the required mask stay fixed.
    let one_bit = required & required.wrapping_neg();
    for control in [required, required & !one_bit] {
        if let Some(mut evaluation) = visit.pops_delivery_evaluation() {
            let _ = rdna::translate::pops::admit_pops_delivery(&mut evaluation, required, control);
        }
    }
}

fn missing_count_delivery(visit: &mut DrawVisit<'_>) {
    // NUM_INSTANCES delivery, by the packet or seed, is the only condition
    // this predicate asks for. Its result does not synthesize a draw count.
    for delivered in [false, true] {
        if let Some(mut evaluation) = visit.draw_delivery_evaluation("draw.instances.proof") {
            let _ = admit_instance_count(&mut evaluation, delivered);
        }
    }
}

fn missing_set_base_delivery(visit: &mut DrawVisit<'_>) {
    // SET_BASE accepts an aligned address. Its delivery decision is
    // invariant over that value, so one aligned address witnesses presence.
    // The premise never supplies this representative to the address consumer.
    for base in [None, Some(crate::mem::GUEST_BASE)] {
        if let Some(mut evaluation) = visit.draw_delivery_evaluation("draw.indirect.set_base") {
            let _ = admit_indirect_base(&mut evaluation, base);
        }
    }
}

fn geometry_mode_partition(visit: &mut DrawVisit<'_>) -> u64 {
    let mut passes = 0;
    for mode in (0..8).filter(|&mode| !targets::is_cb_resolve_mode(mode)) {
        let admitted = if let Some(mut evaluation) = visit.packet_range_evaluation("draw.geometry.cb_mode", "geometry_cb_mode") {
            targets::admit_geometry_color_mode(&mut evaluation, mode)
        } else {
            targets::geometry_mode_supported(mode)
        };
        passes |= u64::from(admitted) << mode;
    }
    passes
}

fn indirect_address_partition(base: u64, visit: &mut DrawVisit<'_>) {
    let max = (u64::MAX - base).min(u64::from(u32::MAX)) as u32;
    for offset in [Some(max), max.checked_add(1)].into_iter().flatten() {
        if let Some(mut evaluation) = visit.packet_range_evaluation("draw.indirect.byte_address", "set_base_offset") {
            admit_indirect_address(&mut evaluation, base, offset);
        }
    }
}

fn index_offset_partition(base: u64, width: u64, visit: &mut DrawVisit<'_>) {
    // At a fixed aligned base and width, every u32 offset through the
    // quotient fits. The next offset represents all larger offsets.
    let max = ((u64::MAX - base) / width).min(u64::from(u32::MAX)) as u32;
    for offset in [Some(max), max.checked_add(1)].into_iter().flatten() {
        let class = if width == 2 { "index_u16" } else { "index_u32" };
        if let Some(mut evaluation) = visit.packet_range_evaluation("draw.index.byte_address", class) {
            admit_index_address(&mut evaluation, base, offset, width);
        }
    }
}

fn index_base_partition(offset: u32, width: u64, visit: &mut DrawVisit<'_>) {
    // Preserve the captured element index. The greatest aligned base at or
    // below MAX - bytes fits. Advancing by one element is the first overflow.
    let bytes = u64::from(offset) * width;
    let last = (u64::MAX - bytes) & !(width - 1);
    for base in [Some(last), last.checked_add(width)].into_iter().flatten() {
        let class = if width == 2 { "index_u16" } else { "index_u32" };
        if let Some(mut evaluation) = visit.packet_range_evaluation("draw.index.byte_address", class) {
            admit_index_address(&mut evaluation, base, offset, width);
        }
    }
}

fn alignment_partition(visit: &mut DrawVisit<'_>, rule: DrawRule, part: u8, alignment: u64) {
    // The formats of these operands require 2- or 4-byte alignment.
    // Divisibility partitions all offsets into aligned and misaligned classes.
    let class = match (rule.id(), part, alignment) {
        ("draw.range.device_alignment", 1, 4) => "indirect_count",
        ("draw.range.device_alignment", 2, 4) => "indirect_records",
        ("draw.range.device_alignment", 5, 4) => "instance_ids",
        (_, 0, 2) => "index_u16",
        (_, 0, 4) => "index_u32",
        _ => {
            visit.check(rule, part, Outcome::Unresolved("alignment_partition_not_proved"), None);
            return;
        }
    };
    for offset in [0, 1] {
        if let Some(mut evaluation) = visit.packet_range_evaluation(rule.id(), class) {
            admit_range_alignment(&mut evaluation, offset, alignment);
        }
    }
    visit.check(rule, part, Outcome::MaskEqual { mask: alignment as u32 - 1, expected: 0 }, None);
}

fn what_if_range(c: &CommandCtx<'_>, cx: &Ctx<'_>, part: u8, range: GuestRange, align: u64, alignment: &'static str, writer: &'static str, visit: &mut DrawVisit<'_>) -> Option<super::super::issue::seam::BufRef> {
    // Index binding: VUID-vkCmdBindIndexBuffer-offset-08783 requires the sum of the offset and the
    // backing address to be "a multiple of the size of the type indicated by indexType".
    // Indirect arguments: VUID-vkCmdDrawIndirect-offset-02710, "offset must be a multiple of 4".
    let shape = capture_decision(Some(visit), part, Some(range.len), draw_range_shape::<true>(range));
    if shape.is_err() {
        for rule in [RANGE_PLACED, RANGE_ALIGN, RANGE_VERSION, RANGE_WRITER] {
            visit.check(rule, part, Outcome::NotApplicable("range_outside_guest_address_space"), None);
        }
        return None;
    }
    let placed = capture_decision(Some(visit), part, Some(range.base), draw_range_placement::<true>(cx.io.arena, range));
    if let Ok(buf) = &placed {
        let check = range_offset_aligned_check::<true>(buf.offset, align);
        visit.survey(SurveyPredicate::production(RANGE_ALIGN, check.branch.unwrap()), part, Some(buf.offset), Some(alignment), None);
    } else {
        alignment_partition(visit, RANGE_ALIGN, part, align);
    }
    let sub = cx.io.arena.submission(c.queue, c.submit);
    production(Some(visit), RANGE_VERSION, part, Some(range.base),
        place_save_hole_check::<true>(cx.io.arena, sub, range));
    let book = cx.unrun.book();
    if let Some(book) = book {
        visit.writer(RANGE_WRITER, part, range, book, writer, cx.io.rec.write_epoch());
    } else {
        visit.check(RANGE_WRITER, part, Outcome::NotApplicable("no_replay_writer_book"), None);
    }
    placed.ok()
}

pub(super) fn missing_index_range_shape(visit: &mut DrawVisit<'_>, base: u64, width: u64) {
    use super::super::ranges::GUEST_END;

    // Both native index widths are positive. The unproved u32 count is
    // split at zero (no fetch) and the last positive count in the guest range.
    // For a known base at or above the guest limit no positive count fits.
    let bound = GUEST_END.checked_sub(base)
        .map_or(0, |bytes| (bytes / width).min(u64::from(u32::MAX)) as u32);
    let mut decide = |class, count| {
        let range = GuestRange { base, len: u64::from(count) * width };
        let domain = "positive u32 index counts at the captured start, bounded by the guest end and index width";
        let result = if let Some(mut evaluation) = visit.evaluation(survey_seal::RANGE_SHAPE, "varied_operand", class,
            rdna::seal::Provenance::Varied { domain, representative: class, preserved: "captured index start and decoded width" },
            0, "draw.range.shape")
        {
            admit_draw_range_shape(&mut evaluation, range)
        } else {
            draw_range_shape::<false>(range).result
        };
        result.is_ok()
    };
    let fits = bound == 0 || decide("fits_guest", bound);
    let rejects = match bound.checked_add(1) {
        Some(next) => {
            let class = if base >= GUEST_END { "base_outside_guest" } else { "crosses_guest_end" };
            !decide(class, next)
        }
        None => true,
    };
    let outcome = if fits && rejects { Outcome::Interval { pass_through: bound } }
        else { Outcome::Unresolved("index_range_partition_changed") };
    visit.check(RANGE_SHAPE, 0, outcome, Some(base));
}

fn observe_restart(regs: &Regs, width: u64, evidence: &mut allwhy::Evidence) {
    if !regs.proven_addr(0x28a94) {
        evidence.unevaluated("restart_index:restart_enable");
    } else if targets::ctx(regs, 0x28a94) & 1 != 0 {
        if !regs.proven_addr(0x30908) || !regs.proven_addr(0x2840c) {
            evidence.unevaluated("restart_index:primitive_or_sentinel");
        } else {
            observe_result(restart_index_ok(regs, width), evidence);
        }
    }
}

fn observe_writers(cx: &Ctx<'_>, range: GuestRange, name: &'static str, evidence: &mut allwhy::Evidence) {
    evidence.dependency(name, evidence.overlapping_writers(range, name != hole::READ_BEFORE_WRITE));
    if cx.unrun.unknown() != 0 {
        evidence.unevaluated("writer_overlap:unknown_range");
    }
}

fn observe_range(cx: &Ctx<'_>, sub: Option<u32>, range: GuestRange, align: u64, alignment: &'static str, writer_reason: &'static str, evidence: &mut allwhy::Evidence) {
    if let Err(name) = draw_range_shape::<false>(range).result {
        evidence.failure(name);
        return;
    }
    cx.images.observe_guest_sync_range(cx.io.arena, range, evidence);
    match draw_range_placement::<false>(cx.io.arena, range).result {
        Ok(buf) if !range_offset_aligned(buf.offset, align) => evidence.failure(alignment),
        Ok(_) => {}
        Err(name) => {
            evidence.failure(name);
            evidence.unevaluated(format!("{alignment}:arena_offset"));
        }
    }
    if let Some(kind) = place_save_hole(cx.io.arena, sub, range) {
        evidence.failure(save_kind_name(kind));
    }
    if cx.unrun.covers(range) {
        observe_writers(cx, range, writer_reason, evidence);
    }
}

fn observe_image(cx: &Ctx<'_>, raw: &[u32; 8], write: bool, read: bool, uses: ImageUses, evidence: &mut allwhy::Evidence, mut shadow: Option<&mut DrawVisit<'_>>) {
    cx.images.observe_texture(cx.io.arena, raw, write, uses, evidence);
    if !read { return; }
    let t = Tsharp::decode(raw);
    let view = crate::gpu::native_frame::images::view_range(&t);
    let (lo, hi) = if write { (view.0, view.0) } else { uses.reach.levels(view.0, view.1, t.min_lod) };
    let layers = super::super::images::texture_layers(raw);
    // (One rule for a draw's storage image and a dispatch's: a 3D UAV T# of a level above 0 spans the volume the store holds, covdesc2t5.)
    let bytes = super::super::images::texture_span(&*cx.images, raw, write);
    // The storage read uses view contents and taint. Its legacy survey also
    // reports possible byte writers, which do not decide the storage read.
    let hit = bytes.is_ok_and(|range| cx.unrun.covers_memory(range));
    if hit && let Ok(range) = bytes {
        observe_writers(cx, range, hole::READ_BEFORE_WRITE, evidence);
    }
    if let Some(visit) = shadow {
        cx.images.what_if_read_view(t.base, lo, hi, layers, visit);
    }
    cx.images.observe_image_reads(t.base, lo, hi, layers, evidence);
}

fn state_rule(id: &'static str) -> DrawRule {
    DrawRule::new(id, "-", REGISTERS)
}

const DRAW_STATE_LEAVES: &[&str] = &[
    "draw.state.topology", "draw.state.polygon", "draw.state.point_size", "draw.state.vertex_outputs",
    "draw.state.assembly", "draw.state.line_mode", "draw.state.line_width", "draw.state.shader_control",
    "draw.state.raster_registers", "draw.state.depth_bounds", "draw.state.depth_bias", "draw.state.stencil",
    "draw.state.sample_mask", "draw.state.alpha_to_coverage", "draw.state.viewport", "draw.state.clip_volume",
    "draw.state.clamp_range", "draw.state.viewport_clamp", "draw.state.blend_equation", "draw.state.blend_offer",
    "draw.state.logic_blend", "draw.state.logic_format", "draw.state.logic_mixed_slots", "draw.state.logic_operation",
];

fn unknown_draw_state(visit: &mut DrawVisit<'_>, missing: &'static str) {
    for &id in DRAW_STATE_LEAVES {
        visit.check(state_rule(id), 0, Outcome::Unresolved(missing), None);
    }
    for rule in [SAMPLE_SHADING, PIXEL_DRAW, STATE_DECODE, SCISSOR, FRAMEBUFFER_EXTENT] {
        visit.check(rule, 0, Outcome::Unresolved(missing), None);
    }
}

pub(super) fn observe_draw_state(
    regs: &Regs, t: &Targets, facts: &DsFacts, sel: ColorSelect, evidence: &mut allwhy::Evidence,
    mut shadow: Option<&mut DrawVisit<'_>>, blend_offer: impl Fn(vk::Format) -> Option<bool>,
) {
    use super::super::drawstate as ds;
    use targets::ctx;
    let prim = regs.get(Space::Uc, 0x242) & 0x3f;
    let rule = state_rule("draw.state.topology");
    let visit = shadow.as_deref_mut().filter(|_| regs.proven_addr(0x30908));
    let primitive = production(visit, rule, 0, Some(u64::from(prim)), state_predicate::topology::<true>(prim));
    if !regs.proven_addr(0x30908) && let Some(visit) = &mut shadow {
        // PRIM_TYPE is six bits. The decoder decides each encoding.
        let mut bits = 0;
        for encoding in 0..64 {
            let result = if let Some(mut evaluation) = visit.packet_range_evaluation("draw.state.topology", "primitive_encoding") {
                admit_draw_topology(&mut evaluation, encoding)
            } else {
                state_predicate::topology::<false>(encoding).value
            };
            bits |= u64::from(result.is_ok()) << encoding;
        }
        visit.check(rule, 0, Outcome::Finite { encodings: 64, pass_bits: bits }, None);
    }
    let topology = match primitive {
        Ok(topology) => Some(topology),
        Err(name) => {
            evidence.failure(name);
            None
        }
    };
    let mode = ctx(regs, 0x28814);
    let polygon_rule = state_rule("draw.state.polygon");
    let decision = state_predicate::polygon_mode::<true>(mode, false);
    let polygon = decision.value;
    let separate_faces = ds::faces_differ(regs, mode, t.depth.and_then(|d| d.bias_format()));
    if let Some(visit) = &mut shadow {
        if matches!(polygon, Err(ds::refusal::POLYGON_FACES)) && separate_faces {
            visit.check(polygon_rule, 0, Outcome::Unresolved("face_order_and_stage_writes_required"), None);
        } else {
            production(Some(visit), polygon_rule, 0, Some(u64::from(mode)), decision);
        }
    }
    let polygon = match polygon {
        Ok(polygon) => Some(polygon),
        // The recorder can split this into exact faces once it has stage memory and order facts.
        Err(ds::refusal::POLYGON_FACES) if separate_faces => {
            evidence.unevaluated("polygon_faces:separate_face_order");
            None
        }
        Err(name) => {
            evidence.failure(name);
            None
        }
    };
    let lines = topology.zip(polygon).map(|(ty, polygon)| matches!(ty, vk::PrimitiveTopology::LINE_LIST | vk::PrimitiveTopology::LINE_STRIP) || polygon == vk::PolygonMode::LINE);
    let points = topology.zip(polygon).map(|(ty, polygon)| ty == vk::PrimitiveTopology::POINT_LIST || polygon == vk::PolygonMode::POINT);
    macro_rules! record {
        ($id:literal, $part:expr, $check:expr) => {{
            let result = production(shadow.as_deref_mut(), state_rule($id), $part, None, $check);
            observe_result(result, evidence);
        }};
    }
    if let Some((ty, polygon)) = topology.zip(polygon) {
        record!("draw.state.point_size", 0, state_predicate::points::<true>(ty, polygon, ctx(regs, 0x2881c), ctx(regs, 0x28a00), ctx(regs, 0x28a04)));
        record!("draw.state.vertex_outputs", 0, state_predicate::vertex_outputs::<true>(ctx(regs, 0x2881c), polygon == vk::PolygonMode::FILL));
    } else {
        if let Some(visit) = &mut shadow {
            for id in ["draw.state.point_size", "draw.state.vertex_outputs"] {
                visit.check(state_rule(id), 0, Outcome::Unresolved("topology_or_polygon_unproved"), None);
            }
        }
        evidence.unevaluated("point_size:topology_or_polygon_mode");
        evidence.unevaluated("vertex_edge_flag:polygon_mode");
    }
    let rule = state_rule("draw.state.assembly");
    let assembly = state_predicate::assembly::<true>(
        mode, 0, ctx(regs, 0x2881c), ctx(regs, 0x28b94), super::super::pastate::unmodeled_rule(ctx(regs, 0x2820c)), lines.unwrap_or(false),
    );
    if let Some(visit) = &mut shadow {
        if assembly.value.is_err() || lines.is_some() {
            production(Some(visit), rule, 0, None, assembly);
        } else {
            visit.check(rule, 0, Outcome::Unresolved("stroke_assembly_depends_on_primitive"), None);
        }
    }
    // The refusal report also retains independent reasons beyond the first.
    let _ = ds::assembly_checks(mode, 0, ctx(regs, 0x2881c), ctx(regs, 0x28b94), super::super::pastate::unmodeled_rule(ctx(regs, 0x2820c)), lines.unwrap_or(false), |name| {
        evidence.failure(name);
        Ok(())
    });
    // The clip rectangles, the line stipple and the conservative mode (`pastate::decide`): each reason it names, where the topology and polygon mode are proved.
    if let Some((ty, polygon)) = topology.zip(polygon) {
        if let Err(name) = super::super::pastate::decide(regs, ty, polygon, t.depth.is_some()) {
            evidence.failure(name);
        }
    }
    if let Some(lines) = lines {
        record!("draw.state.line_mode", 0, state_predicate::line_mode::<true>(ctx(regs, 0x28bdc), lines));
        record!("draw.state.line_width", 0, state_predicate::line_width::<true>(ctx(regs, 0x28a08), lines));
    } else {
        if let Some(visit) = &mut shadow {
            for id in ["draw.state.line_mode", "draw.state.line_width"] {
                visit.check(state_rule(id), 0, Outcome::Unresolved("topology_or_polygon_unproved"), None);
            }
        }
        evidence.unevaluated("line_width_and_mode:topology_or_polygon_mode");
    }
    record!("draw.state.shader_control", 0, state_predicate::shader_control::<true>(ctx(regs, 0x2880c), ctx(regs, 0x28b70)));
    ds::observe_raster(regs, lines, points, t.raster.samples > 1, ds::Handled::PASS_TWO, evidence);
    // The guard band is `pastate`'s (covpa2v): its named refusals, where the table's own check was.
    if let Err(name) = super::super::pastate::guard_band(regs, t.raster.samples > 1) {
        evidence.failure(name);
    }
    if let Some(visit) = &mut shadow {
        match lines.zip(points) {
            Some((lines, points)) => {
                let _ = production(Some(visit), state_rule("draw.state.raster_registers"), 0, None,
                    state_predicate::raster_registers_ms::<true>(regs, lines, points, t.raster.samples > 1));
            }
            None => visit.check(state_rule("draw.state.raster_registers"), 0, Outcome::Unresolved("topology_or_polygon_unproved"), None),
        }
    }
    let dctl = ctx(regs, 0x28800);
    record!("draw.state.depth_bounds", 0, state_predicate::depth_bounds::<true>(dctl, ctx(regs, 0x28020), ctx(regs, 0x28024)));
    record!("draw.state.depth_bias", 0, state_predicate::depth_bias::<true>(regs, mode, false, t.depth.and_then(|d| d.bias_format())));
    let stencil_dctl = (dctl & !8) | (u32::from(targets::tests_can_reject(dctl, t).bounds) << 3);
    record!("draw.state.stencil", 0, state_predicate::stencil::<true>(stencil_dctl, targets::stencil_control(regs), facts.refm, facts.refm_bf, facts.s_test, facts.z_test));
    record!("draw.state.sample_mask", 0, state_predicate::sample_mask::<true>(ctx(regs, 0x28c38), ctx(regs, 0x28c3c), t.raster.samples));
    record!("draw.state.alpha_to_coverage", 0, state_predicate::alpha_to_coverage::<true>(ctx(regs, 0x28b70), ctx(regs, 0x2880c)));

    use super::super::pastate as pa;
    // The state the sealed predicates see after the second pass's rules (`pastate`, covpa2v), as the draw path hands it (`state_of_faces_inner`).
    let area = t.area().unwrap_or((0, 0));
    let range_free = t.depth.is_none_or(|d| !d.has_depth || matches!(d.guest, vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT));
    let fixed_point = !range_free;
    let clip = pa::clip_normal(ctx(regs, 0x28810), polygon.is_none_or(|p| p == vk::PolygonMode::FILL));
    let view = |n| {
        let g = pa::geometry(regs, n, area, || pa::plain_triangles(regs));
        state_predicate::viewport::<true>(g.vte, g.words, true, ds::clip_negative_one(ctx(regs, 0x28810)))
    };
    let [low, high] = pa::clamp_words(ctx(regs, 0x282d0), ctx(regs, 0x282d4), fixed_point);
    let viewport = production(shadow.as_deref_mut(), state_rule("draw.state.viewport"), 0, None, view(0));
    let clamp = match viewport {
        Ok(v) => {
            let depth = [v[4], v[5]];
            // (An unproved polygon mode claims no boundary edge flag failure: `pastate::clip_word`.)
            record!("draw.state.clip_volume", 0, state_predicate::clip_volume::<true>(clip, ctx(regs, 0x2800c), low, high, depth));
            let mut clamp = ds::clamp_range(clip, low, high, depth);
            let mut base = ds::clip_volume(clip, ctx(regs, 0x2800c), low, high, depth).ok().map(|b| (b.0, b.1));
            match pa::fixed_point_range(ctx(regs, 0x2800c), low, high, depth, fixed_point) {
                Ok(Some(range)) => {
                    clamp = Some(range);
                    if let Some(b) = &mut base {
                        b.0 = true;
                    }
                }
                Ok(None) => {}
                Err(name) => evidence.failure(name),
            }
            if let Some(base) = base {
                let zmin_zmax = if regs.proven_addr(0x282d0) && regs.proven_addr(0x282d4) { [low, high] } else { depth };
                match super::super::viewport_clamp::decide(clip, ctx(regs, 0x2800c), ctx(regs, 0x2880c), base, clamp, facts.z_test, range_free, zmin_zmax, depth) {
                    Ok(form) => clamp = form.range,
                    Err(name) => evidence.failure(name),
                }
            }
            let fits = production(shadow.as_deref_mut(), state_rule("draw.state.clamp_range"), 0, None,
                clamp_range_fits_check::<true>(range_free, clamp));
            if !fits {
                evidence.failure(ds::refusal::CLAMP_RANGE);
            }
            Some(clamp)
        }
        Err(name) => {
            if let Some(visit) = &mut shadow {
                for id in ["draw.state.clip_volume", "draw.state.clamp_range"] {
                    visit.check(state_rule(id), 0, Outcome::Unresolved("viewport_zero_depth_absent"), None);
                }
            }
            evidence.failure(name);
            evidence.unevaluated("clip_and_clamp:viewport_zero_depth");
            None
        }
    };
    if ds::vs_out_viewports(ctx(regs, 0x2881c)) {
        for n in 1..ds::VIEWPORTS as u32 {
            if ds::viewport_unprogrammed(ds::viewport_words(regs, n)) {
                if let Some(visit) = &mut shadow {
                    visit.check(state_rule("draw.state.viewport"), n as u8, Outcome::NotApplicable("viewport_unprogrammed"), None);
                }
                continue;
            }
            let viewport = production(shadow.as_deref_mut(), state_rule("draw.state.viewport"), n as u8, None, view(n));
            let rule = state_rule("draw.state.viewport_clamp");
            if let Some(visit) = &mut shadow && (viewport.is_err() || clamp.is_none()) {
                visit.named(rule, n as u8, Outcome::Unresolved("viewport_depth_range_absent"), None, ds::refusal::VS_OUT_VIEWPORT_CLAMP);
            }
            match (viewport, clamp) {
                (Ok(v), Some(clamp)) => {
                    let [zmin, zmax] = pa::clamp_words(ctx(regs, 0x282d0 + 8 * n), ctx(regs, 0x282d4 + 8 * n), fixed_point);
                    let matches = production(shadow.as_deref_mut(), rule, n as u8, None,
                        state_predicate::viewport_clamp::<true>(clip, zmin, zmax, [v[4], v[5]], clamp));
                    // (A viewport depth range outside [0, 1] on a fixed-point attachment needs the clamp viewport 0 has: `state_of_faces_inner`.)
                    let needs = fixed_point && pa::depth_outside_unit([v[4], v[5]]) && clip & (3 << 26) == 0 && clamp.is_none();
                    if !matches || needs {
                        evidence.failure(ds::refusal::VS_OUT_VIEWPORT_CLAMP);
                        evidence.detail(ds::refusal::VS_OUT_VIEWPORT_CLAMP, format!("viewport:{n}"));
                    }
                }
                (Ok(_), None) => evidence.unevaluated(format!("viewport:{n}:clamp_range")),
                (Err(name), _) => {
                    evidence.failure(name);
                    evidence.detail(name, format!("viewport:{n}"));
                }
            }
        }
    }

    let logic = production(shadow.as_deref_mut(), state_rule("draw.state.logic_operation"), 0, None,
        state_predicate::logic_operation::<true>((ctx(regs, 0x28808) >> 16) & 0xff));
    let mut rop_slots = (false, false);
    for (i, slot) in t.colors.iter().enumerate() {
        let Some(slot) = slot else { continue };
        let control = ctx(regs, 0x28780 + 4 * i as u32);
        let blend = !blend_disabled(control);
        if blend && !super::super::targetstate::slot_bypasses_blend(ctx(regs, 0x28c70 + 0x3c * i as u32)) {
            let equation = production(shadow.as_deref_mut(), state_rule("draw.state.blend_equation"), i as u8, None,
                state_predicate::blend_equation::<true>(control));
            if equation.is_err() { evidence.failure(refusal::BLEND_UNSUPPORTED); }
            if let Ok(e) = &equation {
                let constants = [0x28414, 0x28418, 0x2841C, 0x28420].map(|a| ctx(regs, a));
                if let Err(name) = ds::forced_dst_alpha_plan(*e, slot.format, ctx(regs, 0x28c74 + 0x3c * i as u32), sel.mask(i), constants, i) {
                    evidence.failure(name);
                }
            }
            let rule = state_rule("draw.state.blend_offer");
            let check = state_predicate::blend_offer::<true>(slot.format, &blend_offer);
            let offered = check.value;
            if let Some(visit) = &mut shadow {
                if offered.is_some() {
                    production(Some(visit), rule, i as u8, None, check);
                } else {
                    visit.named(rule, i as u8, Outcome::Unresolved("attachment_format_offer_missing"), None, ds::refusal::BLEND_FORMAT);
                }
            }
            match offered {
                Some(false) => evidence.failure(ds::refusal::BLEND_FORMAT),
                Some(true) => {}
                None => evidence.unevaluated(format!("blend_format:color_slot_{i}:device_offer")),
            }
        }
        if let Ok(Some(logic_op)) = logic && sel.mask(i) != 0 {
            if control & (1 << 31) == 0 {
                rop_slots.0 = true;
                if let Err(name) = ds::forced_dst_alpha_logic(ctx(regs, 0x28c74 + 0x3c * i as u32), logic_op, slot.format, sel.mask(i)) { evidence.failure(name); }
                if let Some(visit) = &mut shadow {
                    production(Some(visit), state_rule("draw.state.logic_blend"), i as u8, None, blend_disabled_check::<true>(control));
                    production(Some(visit), state_rule("draw.state.logic_format"), i as u8, None, state_predicate::logic_format::<true>(slot.format));
                }
                if blend { evidence.failure(ds::refusal::LOGIC_OP_BLEND); }
                if !ds::takes_logic_op(slot.format) { evidence.failure(ds::refusal::LOGIC_OP_FLOAT); }
            } else {
                rop_slots.1 = true;
            }
        }
    }
    if let Some(visit) = &mut shadow {
        production(Some(visit), state_rule("draw.state.logic_mixed_slots"), 0, None,
            logic_slots_compatible_check::<true>(rop_slots));
    }
    if !logic_slots_compatible(rop_slots) { evidence.failure(ds::refusal::LOGIC_OP_SLOTS); }
    observe_result(logic, evidence);
}
