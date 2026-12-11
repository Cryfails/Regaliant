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
        passed: bool,
        branch: Option<DrawBranch>,
    }

    impl SurveyPredicate {
        pub(super) fn evaluate<T>(
            rule: DrawRule, predicate: impl FnOnce() -> T, passed: impl FnOnce(&T) -> bool,
        ) -> (T, Self) {
            let result = predicate();
            let proof = Self { rule, passed: passed(&result), branch: None };
            (result, proof)
        }

        pub(super) fn from_branch(branch: DrawBranch) -> Self {
            let (gate, passed) = match branch {
                DrawBranch::Accepted(gate) => (gate, true),
                DrawBranch::Refused(gate, _) => (gate, false),
            };
            let rule = match gate {
                DrawGate::InstanceCount => super::COUNT_PROOF,
                DrawGate::IndirectBase => super::INDIRECT_BASE,
                DrawGate::RangeShape => super::RANGE_SHAPE,
                DrawGate::RangePlacement => super::RANGE_PLACED,
                DrawGate::BufferDescriptor => super::STAGE_BUFFER,
            };
            Self { rule, passed, branch: Some(branch) }
        }

        pub(in crate::gpu::native_frame) fn branch(self) -> Option<DrawBranch> { self.branch }

        pub(super) fn item_descendants(self, rule: DrawRule) -> Self {
            Self { rule, passed: self.passed, branch: None }
        }

        pub(in crate::gpu::native_frame) fn rule(self) -> DrawRule { self.rule }
        pub(in crate::gpu::native_frame) fn passed(self) -> bool { self.passed }
    }
}

pub(in crate::gpu::native_frame) use native::SurveyPredicate;

fn capture<T>(
    visit: Option<&mut DrawVisit<'_>>, rule: DrawRule, part: u8, value: Option<u64>,
    predicate: impl FnOnce() -> Result<T, &'static str>,
) -> Result<T, &'static str> {
    let Some(visit) = visit else { return predicate() };
    let (result, proof) = SurveyPredicate::evaluate(rule, predicate, Result::is_ok);
    visit.survey(proof, part, value, result.as_ref().err().copied(), None);
    result
}

fn capture_decision<T>(
    visit: Option<&mut DrawVisit<'_>>, part: u8, value: Option<u64>, decision: DrawDecision<T>,
) -> Result<T, &'static str> {
    if let Some(visit) = visit {
        let reason = decision.result.as_ref().err().copied();
        visit.survey(SurveyPredicate::from_branch(decision.branch.expect("draw decision was observed")), part, value, reason, None);
    }
    decision.result
}

fn capture_flag(
    visit: &mut DrawVisit<'_>, rule: DrawRule, part: u8, value: Option<u64>,
    reason: Option<&'static str>, predicate: impl FnOnce() -> bool,
) {
    let (_, proof) = SurveyPredicate::evaluate(rule, predicate, |passed| *passed);
    visit.survey(proof, part, value, reason, None);
}

fn capture_mask(
    visit: &mut DrawVisit<'_>, rule: DrawRule, part: u8, word: Option<u32>, mask: u32,
    reason: Option<&'static str>,
) {
    if let Some(word) = word {
        capture_flag(visit, rule, part, Some(u64::from(word)), reason, || clear_packet_bits(word, mask));
    } else {
        let outcome = Outcome::MaskEqual { mask, expected: 0 };
        if let Some(reason) = reason {
            visit.named(rule, part, outcome, None, reason);
        } else {
            visit.check(rule, part, outcome, None);
        }
    }
}

fn capture_selector(
    visit: &mut DrawVisit<'_>, rule: DrawRule, part: u8, value: Option<u64>,
    route: &'static str, predicate: impl FnOnce() -> bool,
) {
    let (taken, proof) = SurveyPredicate::evaluate(rule, predicate, |passed| *passed);
    visit.survey(proof, part, value, None, Some(Outcome::Selector { taken, route }));
}

impl<C: allwhy::Census, P: PicturePolicy> DrawLane<C, P> {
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
            op::DRAW_INDEX_OFFSET_2 | op::DRAW_INDEX_2 => match if c.opcode == op::DRAW_INDEX_2 { self.plan_index2(c, cx) } else { self.plan_offset(c, cx) } {
                Ok(Some(i)) => issue = Some(i),
                Ok(None) => return,
                Err(s) => {
                    out.push(Reason::own(s.name));
                    ranges_unknown = true;
                }
            },
            _ => match self.plan_indirect(c, cx) {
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
                    if let Err(n) = state.validate(caps, GraphicsShaders { vertex: program.vertex, geometry: vk::ShaderEXT::null(), fragment: program.pixel.unwrap_or_default() }) {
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
                    let (findings, _) = unrun_findings(cx, pair, [v, p], issue.as_ref().unwrap_or(&dummy), cx.io.arena.submission(at.queue, at.submit), true);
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
const RESOLVE_VIEW: DrawRule = DrawRule::new("draw.resolve.target_view", "-", "Vulkan VkRenderingAttachmentInfo; native attachment bind result");
const RESOLVE_ALIAS: DrawRule = DrawRule::new("draw.resolve.distinct_images", refusal::COLOR_SLOTS_ALIAS_RESOLVE, "Vulkan multisample resolve attachment; native image identity");
const TARGET_DECODE: DrawRule = DrawRule::new("draw.targets.decoded", "-", "AMD CB/DB and raster registers; native target decoder");
const NATIVE_DRAW: DrawRule = DrawRule::new("draw.native.result", "-", "actual draw recorder and canonical draw verdict");
const NATIVE_TAINT: DrawRule = DrawRule::new("draw.native.clean_inputs", "-", "command-local Unrun taint book");
const STAGE_SOURCE: &str = "saved game shader, AMD RDNA2 ISA operands and translated stage binding contract";
pub(super) const DRAW_START: DrawRule = DrawRule::new("draw.recorder.start", "-", "actual device recorder draw-start result");
pub(super) const ISSUE_PLANNED: DrawRule = DrawRule::new("draw.packet.geometry_planned", "-", PACKET);
pub(super) const STAGE_PREPARE: DrawRule = DrawRule::new("draw.stage.prepared", refusal::STAGE_PREPARE_FAILED, STAGE_SOURCE);
pub(super) const PROGRAM_STORE: DrawRule = DrawRule::new("draw.program.store", "-", "native graphics store and translated graphics key");
pub(super) const DEPTH_OVERWRITE: DrawRule = DrawRule::new("draw.depth.overwrite_coverage", "-", "Vulkan rasterization and game vertex positions; current native depth/stencil plane producer proof");
pub(super) const TARGET_NATIVE_BIND: DrawRule = DrawRule::new("draw.target.native_binding", "-", "actual native image-store attachment result");
pub(super) const INERT_REGISTERS: DrawRule = DrawRule::new("draw.inert_registers", "-", REGISTERS);
pub(super) const INERT_STAGE_CODE: DrawRule = DrawRule::new("draw.inert_stage_code", "-", STAGE_SOURCE);
pub(super) const INERT_DEPTH_SETUP: DrawRule = DrawRule::new("draw.inert_depth_setup", "-", "Vulkan VkAttachmentLoadOp; depth target ledger and actual bind result");
pub(super) const RESOLVE_SOURCE_LOAD: DrawRule = DrawRule::new("draw.resolve.source_load_plan", "-", "Vulkan VkAttachmentLoadOp and native color load plan");
pub(super) const RESOLVE_RECORDING: DrawRule = DrawRule::new("draw.resolve.recording", "-", "Vulkan VkRenderingInfo; actual image-use, command buffer and begin-rendering results");
pub(super) const REFUSED_WRITERS: DrawRule = DrawRule::new("draw.refused_writer_set", "-", "command-ordered native Unrun range and image ledger");
const STAGE_INPUT: DrawRule = DrawRule::new("draw.stage.input_version", "-", "command-entry save versions and Unrun producer book");
const STAGE_ITEM: DrawRule = DrawRule::new("draw.stage.items", "-", STAGE_SOURCE);
const STAGE_BUFFER: DrawRule = DrawRule::new("draw.stage.buffer_descriptor", "-", "AMD RDNA2 ISA Tables 33/37 and native shader buffer access");
const STAGE_IMAGE: DrawRule = DrawRule::new("draw.stage.image_descriptor", "-", "AMD RDNA2 ISA Tables 45/47 and native shader image access");
const STAGE_TABLE: DrawRule = DrawRule::new("draw.stage.table_descriptor", "-", STAGE_SOURCE);
const STAGE_SAMPLER: DrawRule = DrawRule::new("draw.stage.sampler_descriptor", "-", "AMD RDNA2 ISA Table 46; native Vulkan sampler");
const STAGE_DYNAMIC: DrawRule = DrawRule::new("draw.stage.device_selection", "-", STAGE_SOURCE);
const RESOURCE_DESCENDANTS: DrawRule = DrawRule::new("draw.stage.resource_descendants", "-", STAGE_SOURCE);
const STAGE_GUEST_SYNC: DrawRule = DrawRule::new("draw.stage.buffer_image_sync", "-", "Vulkan buffer/image copy availability and native image ledger");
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
const STAGE_EMPTY_BUFFER: DrawRule = DrawRule::new("draw.stage.empty_buffer", refusal::BUFFER_EMPTY, "VkPhysicalDeviceRobustness2FeaturesEXT.nullDescriptor");
const STAGE_STORAGE_STAGE: DrawRule = DrawRule::new("draw.stage.image_storage_stage", refusal::STORAGE_IMAGE_VERTEX, STAGE_SOURCE);
const STAGE_TABLE_SHAPE: DrawRule = DrawRule::new("draw.stage.image_table_extent", "-", "Native runtime image-table layout and bindless::table_gate");
const STAGE_TABLE_SELECTION: DrawRule = DrawRule::new("draw.stage.image_table_selection", "-", STAGE_SOURCE);
const PIXEL_STORAGE: DrawRule = DrawRule::new("draw.program.pixel_storage_order", "-", "AMD RDNA2 ISA shader storage and Vulkan fragment operation ordering");
const PIXEL_TESTS: DrawRule = DrawRule::new("draw.program.pixel_tests_declaration", targets::refusal::PS_SHADER_CONTROL_DIFFERS, REGISTERS);
const PIXEL_POPS: DrawRule = DrawRule::new("draw.program.pixel_interlock_declaration", targets::refusal::PS_SHADER_CONTROL_DIFFERS, REGISTERS);
const PIXEL_POPS_PROOF: DrawRule = DrawRule::new("draw.program.pixel_interlock_delivery", "-", REGISTERS);
const DRAW_RESOLVE_JOBS: DrawRule = DrawRule::new("draw.program.resolver_capacity", resolve::refusal::TOO_MANY, "native resolver job limit");
const DRAW_RESOLVE_RING: DrawRule = DrawRule::new("draw.program.resolver_available", resolve::refusal::NO_RING, "actual native resolver ring");
const MRT_CLASSES: DrawRule = DrawRule::new("draw.program.mrt_classes", "-", "Vulkan fragment output and attachment format compatibility");

impl<C: allwhy::Census, P: PicturePolicy> DrawLane<C, P> {
    pub(super) fn what_if_prefix(&self, c: &CommandCtx<'_>, cx: &Ctx<'_>, visit: &mut DrawVisit<'_>) {
        let indexed = super::super::regs::regvalid::indexed_geometry(c.opcode);
        let words = draw_packet_words(c.opcode);
        capture_flag(visit, OPCODE, 0, Some(u64::from(c.opcode)), None, || draw_opcode_supported(c.opcode));
        let instances = instance_count_proof::<true>(c);
        let value = instances.result.is_ok().then_some(u64::from(c.num_instances));
        let _ = capture_decision(Some(visit), 0, value, instances);
        if words == 0 {
            return;
        }
        let mode = c.regs.proven_addr(targets::CB_COLOR_CONTROL).then(|| targets::cb_mode(c.regs));
        targets::what_if_pops(c.regs, mode, || self.dev.pixel_interlock(), visit);
        let geometry = |visit: &mut DrawVisit<'_>| {
            // The target decoder's own check rejects unknown mode encodings after the VGT gate.
            if let Some(mode) = mode {
                capture_flag(visit, CB_GEOMETRY_MODE, 0, Some(u64::from(mode)), None, || targets::geometry_mode_supported(mode));
            } else {
                visit.check(CB_GEOMETRY_MODE, 0,
                    wifdraw::field_subset(0xff & !(1 << targets::CB_MODE_RESOLVE), targets::geometry_mode_supported), None);
            }
            capture_flag(visit, PAYLOAD, 0, Some(c.payload.len() as u64), None, || draw_payload_complete(c));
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
                            capture_flag(visit, INDEX_MAX, 0, Some(u64::from(max)), None, || index_end_fits(max, offset, count));
                        }
                        _ => visit.check(INDEX_MAX, 0, Outcome::DrawDomain(Domain::IndexEnd { max, offset, count }), max.map(u64::from)),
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
                capture_flag(visit, INDEX_BASE_ALIGN, 0, Some(base), None, || range_offset_aligned(base, width));
            } else {
                visit.check(INDEX_BASE_ALIGN, 0, Outcome::MaskEqual { mask: width as u32 - 1, expected: 0 }, None);
            }
            if count == Some(0) {
                visit.check(RANGE_SHAPE, 0, Outcome::NotApplicable("no_index_fetch"), None);
                return;
            }
            let Some((base, offset)) = base.zip(offset) else {
                visit.check(INDEX_BASE_ADD, 0, Outcome::Unresolved("joint_index_address_or_offset_absent"), base);
                return;
            };
            let (start, proof) = SurveyPredicate::evaluate(INDEX_BASE_ADD,
                || index_start(base, offset, width), Option::is_some);
            visit.survey(proof, 0, start, None, None);
            if let Some((base, count)) = start.zip(count) {
                let range = GuestRange { base, len: u64::from(count) * width };
                let placed = what_if_range(c, cx, 0, range, width, refusal::INDEX_BASE_MISALIGNED, refusal::INDEX_UNRUN_WRITER, visit);
                let verdict = self.index_binding_proof(cx.io.arena, placed.map(|buf| Place { range, buf }));
                if let Some(verdict) = verdict {
                    let _ = capture(Some(visit), INDEX_BINDING, 0, None, || verdict.map_err(|skip| skip.name));
                } else {
                    visit.check(INDEX_BINDING, 0, Outcome::Unresolved("index_backing_unplaced"), None);
                }
            } else {
                visit.check(RANGE_SHAPE, 0, Outcome::Unresolved("index_range_extent_absent"), start);
            }
        };
        if c.regs.proven_addr(0x3090c) {
            if let Ok((_, width)) = index_type_of(c.regs) {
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
        capture_mask(visit, INDIRECT_SGPR, 0, word(1), u32::MAX, None);
        if let Some(loc) = word(2) {
            capture_flag(visit, INDIRECT_SGPR, 1, Some(u64::from(loc)), None, || indirect_start_loc(loc));
        } else {
            visit.check(INDIRECT_SGPR, 1, Outcome::DrawDomain(Domain::ZeroOrRange { first: GS_USER_DATA, last: GS_USER_DATA + 31 }), None);
        }
        let base_proof = indirect_base_proof::<true>(c);
        let operand = base_proof.result.as_ref().ok().copied();
        let base = if let Ok(base) = capture_decision(Some(visit), 0, operand, base_proof) {
            if let Some(offset) = word(0) {
                let (base, proof) = SurveyPredicate::evaluate(INDIRECT_ADD,
                    || indirect_start(base, offset), Option::is_some);
                visit.survey(proof, 0, Some(u64::from(offset)), None, None);
                base
            } else {
                let room = u64::MAX - base;
                visit.check(INDIRECT_ADD, 0, Outcome::Interval { pass_through: room.min(u64::from(u32::MAX)) as u32 }, None);
                None
            }
        } else {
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
                capture_flag(visit, INDIRECT_COUNT_OFFER, 0, None, None, || self.dev.has_draw_indirect_count());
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
            let limit = caps.max_indirect_count.max(1);
            if let Some(count) = count {
                capture_flag(visit, INDIRECT_COUNT, 0, Some(u64::from(count)), None, || indirect_count_fits(count, caps.max_indirect_count));
            } else {
                visit.check(INDIRECT_COUNT, 0, Outcome::Interval { pass_through: limit }, None);
            }
            let stride = word(7);
            let stride_rule = |visit: &mut DrawVisit<'_>| {
                if let Some(stride) = stride {
                    capture_flag(visit, INDIRECT_STRIDE, 0, Some(u64::from(stride)), None, || indirect_stride_ok(stride, record));
                } else {
                    visit.check(INDIRECT_STRIDE, 0, Outcome::DrawDomain(Domain::Stride { min: record as u32 }), None);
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
        capture_flag(visit, INDIRECT_INSTANCE, 0, None, None, || indirect_first_instance_offered(caps));
        if let Some((base, (count, stride))) = base.zip(count.zip(stride)) {
            let range = GuestRange { base, len: u64::from(count - 1) * u64::from(stride) + record };
            what_if_range(c, cx, 2, range, 4, refusal::INDIRECT_ARGS_MISALIGNED, refusal::INDIRECT_ARGS_UNRUN_WRITER, visit);
        } else {
            visit.check(RANGE_SHAPE, 2, Outcome::Unresolved("indirect_record_base_count_or_stride_absent"), base);
        }
        if indexed {
            capture_flag(visit, INDEX_EMPTY, 0, Some(u64::from(c.index_count)), None, || !zero_draw_count(c.index_count));
            self.what_if_index_range(c, cx, Some(c.index_base), Some(0), Some(c.index_count), visit);
        }
        // The packet count bounds the array even when the execution-time count word is missing.
        // AMD PAL palCmdBuffer.h: DrawIndirectArgs and DrawIndexedIndirectArgs. An unsaved span
        // has the same word domains at every ordinal; evaluate it once and retain its exact extent.
        let sub = cx.io.arena.submission(c.queue, c.submit);
        let count_enabled = if multi { word(3).map(|flags| flags & (1 << 30) != 0) } else { Some(false) };
        let selected = match count_enabled {
            Some(false) => count,
            Some(true) => word(5).zip(word(6)).and_then(|(lo, hi)| {
                let address = u64::from(lo) | (u64::from(hi) << 32);
                read_argument_word(cx, sub, address).exact.zip(count).map(|(word, max)| word.min(max))
            }),
            None => None,
        };
        visit.guarded("argument_resolver_reached", |visit| {
            if let Some(n) = selected {
                capture_selector(visit, INDIRECT_RECORDS, 0, Some(u64::from(n)), "selected_indirect_records", || n != 0);
            } else {
                visit.check(INDIRECT_RECORDS, 0, Outcome::DrawDomain(Domain::IndirectSelection { max: count }), None);
            }
            let evaluate_records = |visit: &mut DrawVisit<'_>| {
                let inspect = |visit: &mut DrawVisit<'_>, first, end, address: Option<u64>| {
                    visit.indirect_records(first, end, |visit| {
                        let args: [ArgumentWord; 5] = std::array::from_fn(|i| {
                            if i == 4 && !indexed {
                                return ArgumentWord::default();
                            }
                            address.and_then(|addr: u64| addr.checked_add(i as u64 * 4))
                                .map_or_else(ArgumentWord::default, |addr| read_argument_word(cx, sub, addr))
                        });
                        let actual_fields = &args[..(record / 4) as usize];
                        capture_flag(visit, INDIRECT_RECORDS, 1, address, None,
                            || actual_fields.iter().all(|arg| arg.exact.is_some()));
                        visit_indirect_record(visit, indexed, word(2), c.index_count, args);
                    });
                };
                let n = selected.or(count);
                if n == Some(0) {
                    return;
                }
                match (n, base, stride) {
                    (Some(n), Some(base), Some(stride)) if indirect_stride_ok(stride, record) => {
                        walk_argument_array(cx.io.arena, base, u64::from(stride), record, n, |first, end, address| {
                            inspect(visit, first, Some(end), address);
                        });
                    }
                    (_, _, Some(stride)) if count.is_some_and(|n| n > 1) && !indirect_stride_ok(stride, record) => {
                        visit.check(INDIRECT_RECORDS, 1, Outcome::NotApplicable("invalid_indirect_stride"), None);
                    }
                    _ => inspect(visit, 0, n, None),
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
            match index_type_of(regs) {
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
        let instance = capture(shadow.as_deref_mut(), STAGE_SLOT, 0, None, || instance_slot_for(indirect, pair));
        observe_result(instance, evidence);
        if indirect {
            if let Some(&loc) = c.payload.get(2) {
                let result = capture(shadow.as_deref_mut(), STAGE_SLOT, 1, Some(u64::from(loc)),
                    || indirect_slot(pair, loc));
                observe_result(result, evidence);
            } else if let Some(visit) = &mut shadow {
                visit.check(STAGE_SLOT, 1, Outcome::Unresolved("indirect_location_word_absent"), None);
            }
        }
        if c.opcode == op::DRAW_INDEX_2 && pair.vertex.fetch.names_instance_id() != Ok(false) {
            if let Some(table) = c.instance_ids.filter(|&table| table != 0) {
                let instance_visit = if regs_proved { shadow.as_deref_mut() } else { None };
                let _ = capture(instance_visit, INSTANCE_TABLE, 0, Some(table), || {
                    let mut first = None;
                    self.instance_id_table_checks(pair, table, |name| {
                        first.get_or_insert(name);
                        evidence.failure(name);
                        Ok(())
                    })?;
                    first.map_or(Ok(()), Err)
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
        let decoded = capture(state_visit.as_deref_mut(), DRAW_STATE, 0, None,
            || targets::decode_with(regs, sel, &modes));
        match decoded {
            Ok((t, facts)) => {
                let shading = capture(state_visit.as_deref_mut(), SAMPLE_SHADING, 0, None,
                    || super::super::msaa::sample_shading_offered(t.raster.per_sample, self.dev.caps()));
                observe_result(shading, evidence);
                if let Some(p) = &pair.pixel {
                    pixel_invocation = Some(SurveyPredicate::evaluate(PIXEL_INVOKED,
                        || !targets::ps_no_consumer(targets::ctx(regs, 0x2880c), targets::ctx(regs, 0x28b70), &facts, t.color_count() > 0),
                        |invoked| *invoked));
                    let pixel = capture(state_visit.as_deref_mut(), PIXEL_DRAW, 0, None,
                        || targets::ps_draw_of(regs, &facts, &t, p.writes_memory, modes.early_and_late));
                    observe_result(pixel, evidence);
                } else if let Some(visit) = &mut state_visit {
                    visit.check(PIXEL_DRAW, 0, Outcome::NotApplicable("no_pixel_program"), None);
                }
                observe_draw_state(regs, &t, &facts, sel, evidence, state_visit.as_deref_mut(),
                    super::super::drawstate::observed_blend_offer);
                let state = capture(state_visit.as_deref_mut(), STATE_DECODE, 0, None,
                    || match state_of_faces_with::<true>(regs, &t, &facts, sel, indexed, None) {
                        Err(super::super::drawstate::refusal::POLYGON_FACES) => state_of_faces_with::<true>(regs, &t, &facts, sel, indexed, Some(super::super::drawstate::FRONT_FACES_ONLY)),
                        result => result,
                    });
                match state {
                    Ok(state) => {
                        let (empty, proof) = SurveyPredicate::evaluate(SCISSOR, || state.scissors_empty(), |empty| *empty);
                        if let Some(visit) = &mut state_visit {
                            visit.survey(proof, 0, None, None, Some(Outcome::Selector { taken: empty, route: "empty_scissors" }));
                        }
                        if empty {
                            if let Some(visit) = &mut state_visit {
                                visit.check(FRAMEBUFFER_EXTENT, 0, Outcome::NotApplicable("empty_scissors"), None);
                            }
                            return;
                        }
                        if let Some(extent) = t.attachless {
                            let (fit, proof) = SurveyPredicate::evaluate(FRAMEBUFFER_EXTENT,
                                || framebuffer_fits(extent, self.dev.max_framebuffer()), |fit| *fit);
                            if let Some(visit) = &mut state_visit { visit.survey(proof, 0, None, None, None); }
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
                    targets::observe_bound_image_specs(regs, sel, evidence);
                } else {
                    evidence.unevaluated("draw_target_bindings:register_proof");
                }
            }
        }
        if let Some(visit) = &mut shadow {
            match pixel_invocation {
                Some((taken, proof)) => visit.survey(proof, 1, None, None, Some(Outcome::Selector { taken, route: "pixel_invoked" })),
                None => visit.check(PIXEL_INVOKED, 1, if pair.pixel.is_none() { Outcome::NotApplicable("no_pixel_program") }
                    else { Outcome::Unresolved("pixel_invocation_targets_unavailable") }, None),
            }
        }
        let sub = cx.io.arena.submission(at.queue, at.submit);
        self.observe_stage_items(cx, sub, &pair.vertex, "vertex", evidence, shadow.as_deref_mut());
        if let Some(p) = &pair.pixel {
            match pixel_invocation.map(|(invoked, _)| invoked) {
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
            let version = capture(shadow.as_deref_mut(), STAGE_INPUT, part, Some(base), || {
                super::super::guest::unversioned_save_hole(cx.io.arena, sub, r).map_or(Ok(()), |kind| Err(save_kind_name(kind)))
            });
            if let Err(name) = version {
                evidence.failure(name);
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
                        match io.table_extent_len(g.res) {
                            Ok(len) => what_if_table_selection(visit, part, g.res, len, None),
                            Err(name) => visit.named(STAGE_TABLE_SHAPE, part, Outcome::Exact(false), Some(g.res as u64), name),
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
        let (decoded, proof) = SurveyPredicate::evaluate(STAGE_ITEM, || io.items(), Result::is_ok);
        if let Some(visit) = &mut shadow {
            let reason = decoded.as_ref().err().copied();
            visit.survey(proof, part, None, reason, None);
            visit.survey(proof.item_descendants(RESOURCE_DESCENDANTS), part, None, reason, None);
        }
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
                                let owed = cx.images.guest_sync_owed(cx.io.arena, r);
                                let admission = capture(Some(visit), STAGE_GUEST_SYNC, part, Some(r.base), || {
                                    owed.then(|| cx.images.guest_sync_refusal(cx.io.arena, r)).flatten().map_or(Ok(()), Err)
                                });
                                if owed && admission.is_ok() {
                                    visit.check(STAGE_GUEST_SYNC, part,
                                        Outcome::Unresolved("image_to_buffer_sync_not_recorded_at_preflight"), Some(r.base));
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
                        let address = matches!(item, Item::Address { .. });
                        let (allowed, proof) = SurveyPredicate::evaluate(STAGE_EMPTY_BUFFER,
                            || address || self.dev.null_descriptors(), |allowed| *allowed);
                        if let Some(visit) = &mut shadow {
                            if address {
                                visit.check(STAGE_EMPTY_BUFFER, part, Outcome::NotApplicable("address_item"), Some(res as u64));
                            } else {
                                visit.survey(proof, part, Some(res as u64), None, None);
                            }
                        }
                        if !allowed { evidence.failure(refusal::BUFFER_EMPTY); }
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
                            capture_flag(visit, STAGE_STORAGE_STAGE, part, Some(res as u64), None, || storage_stage_supported(if stage == "vertex" { GfxStage::Vertex } else { GfxStage::Pixel }));
                        } else {
                            visit.check(STAGE_STORAGE_STAGE, part, Outcome::NotApplicable("sampled_image"), Some(res as u64));
                        }
                    }
                    if write && stage == "vertex" {
                        evidence.failure(refusal::STORAGE_IMAGE_VERTEX);
                    }
                    let raw = capture(shadow.as_deref_mut(), STAGE_IMAGE, part, Some(res as u64),
                        || if write { io.storage_texture(res) } else { io.texture(res) });
                    match raw {
                        Ok(raw) => observe_image(cx, &raw, write, !write || io.is_read(res), io.image_uses_of(res), evidence, shadow.as_deref_mut()),
                        Err(name) => {
                            evidence.failure(name);
                            evidence.unevaluated(format!("draw_{stage}_image:{res}:descriptor"));
                        }
                    }
                }
                Item::ImageTable { res, .. } => {
                    let descriptor = capture(shadow.as_deref_mut(), STAGE_TABLE, part, Some(res as u64), || io.table(res));
                    match descriptor {
                    Ok(entries) => {
                        let len = entries.len() as u64;
                        let gate = super::super::bindless::table_gate(len.min(u64::from(tr::IMAGE_TABLE_LEN)));
                        if let Some(visit) = &mut shadow {
                            let _ = capture(Some(visit), STAGE_TABLE_SHAPE, part, Some(len),
                                || super::super::bindless::table_gate(len));
                            what_if_table_selection(visit, part, res, entries.len(), None);
                            let mut private = allwhy::Evidence::default();
                            for (i, entry) in entries.iter().enumerate() {
                                let which = ((res as u64) << 32) | i as u64;
                                visit.guarded("table_slot_selected", |visit| {
                                    let uses = io.image_uses_of(res);
                                    let _ = capture(Some(visit), STAGE_DYNAMIC, part, Some(which), || {
                                        // The binding pass leaves unusable rows at the null slot.
                                        let entry = entry.as_ref().ok_or("image_table_entry:unusable_in_prepare")?;
                                        table_entry_unproven(&cx.unrun, &*cx.images, &entry.raw, uses.reach).map_or(Ok(()), Err)
                                    });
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
                    let descriptor = capture(shadow.as_deref_mut(), STAGE_SAMPLER, part, Some(res as u64), || io.sampler(res));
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
        let (same_stage, proof) = SurveyPredicate::evaluate(STAGE_BIND,
            || stored_pixel_stage_matches(program, pair), |same| *same);
        if let Some(visit) = &mut shadow { visit.survey(proof, 2, None, None, None); }
        if !same_stage {
            evidence.failure(refusal::STORE_BINDINGS_DIFFER);
        }
        match resolver_jobs(pair, issue) {
            Ok(jobs) => {
                if let Some(visit) = &mut shadow {
                    capture_flag(visit, DRAW_RESOLVE_JOBS, 0, Some(jobs as u64), None, || resolver_jobs_fit(jobs));
                    if jobs == 0 {
                        visit.check(DRAW_RESOLVE_RING, 0, Outcome::NotApplicable("no_resolver_jobs"), None);
                    } else {
                        capture_flag(visit, DRAW_RESOLVE_RING, 0, None, None, || resolver_ring_present(cx.ring));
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
                    let binding = capture(shadow.as_deref_mut(), STAGE_BIND, part, None, || check_program(program, kind, &items));
                    observe_result(binding, evidence);
                    if items.iter().any(|item| matches!(item, Item::StorageImage { .. })) || stores_gpu_image(io) {
                        if !storage_stage_supported(kind) {
                            evidence.failure(refusal::STORAGE_IMAGE_VERTEX);
                        } else {
                            let (reasons, proof) = SurveyPredicate::evaluate(PIXEL_STORAGE, || {
                                let mut reasons = Vec::new();
                                let _ = pixel_storage_checks(c.regs, tgt, program.ps_early_tests, ps, |name| {
                                    evidence.failure(name);
                                    reasons.push(name);
                                    Ok(())
                                });
                                reasons
                            }, Vec::is_empty);
                            if let Some(visit) = &mut shadow {
                                if reasons.is_empty() {
                                    if ps.is_some() { visit.survey(proof, part, None, None, None); }
                                } else {
                                    for name in reasons {
                                        visit.survey(proof, part, None, Some(name), None);
                                    }
                                }
                            }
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
                let (compatible, proof) = SurveyPredicate::evaluate(PIXEL_TESTS,
                    || stored_tests_match(program, shader, writes, modes.early_and_late), |ok| *ok);
                if let Some(visit) = &mut shadow { visit.survey(proof, 1, None, None, None); }
                if !compatible {
                    evidence.failure(targets::refusal::PS_SHADER_CONTROL_DIFFERS);
                }
            } else {
                if let Some(visit) = &mut shadow { visit.check(PIXEL_TESTS, 1, Outcome::Unresolved("pixel_memory_writes_unavailable"), None); }
                evidence.unevaluated("pixel_test_order:shader_memory_writes");
            }
            let (same_pops, proof) = SurveyPredicate::evaluate(PIXEL_POPS,
                || stored_pops_match(program, pops), |same| *same);
            if let Some(visit) = &mut shadow { visit.survey(proof, 1, None, None, None); }
            if !same_pops {
                evidence.failure(targets::refusal::PS_SHADER_CONTROL_DIFFERS);
            }
            let delivery = capture(shadow.as_deref_mut(), PIXEL_POPS_PROOF, 1, None,
                || targets::pops_delivery(c.regs, program.pops_delivery_mask));
            observe_result(delivery, evidence);
        }
        if pair.pixel_off.is_none() {
            let bound: [Option<vk::Format>; 8] = std::array::from_fn(|i| tgt.colors[i].map(|c| c.format));
            let compatible = capture(shadow.as_deref_mut(), MRT_CLASSES, 1, None, || {
                crate::gpu::native_pass::direct::store_client::check_mrt_classes(&program.mrt, &bound).map_err(|e| e.name())
            });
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
            let decoded = capture(shadow.as_deref_mut(), STAGE_SAMPLER, part, Some(res as u64), || io.sampler(res));
            let words = match decoded {
                Ok(words) => words,
                Err(name) => { evidence.failure(name); continue; }
            };
            let check = |uses, evidence: &mut allwhy::Evidence, shadow: Option<&mut DrawVisit<'_>>| {
                let compatible = capture(shadow, STAGE_SAMPLER_SPEC, part, Some(res as u64), || {
                    cx.images.survey_sampler_compare(&words, compare, uses).map_or(Ok(()), Err)
                });
                if let Err(name) = compatible {
                    evidence.failure(name);
                }
            };
            if io.paired(bindless, res) {
                for pair in io.pairs.iter().filter(|p| p.smp == res) {
                    let uses = capture(shadow.as_deref_mut(), STAGE_SAMPLER_USE, part, Some(res as u64),
                        || io.pair_uses(pair));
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
                let uses = capture(shadow.as_deref_mut(), STAGE_SAMPLER_USE, part, Some(res as u64),
                    || io.uses_of(res, compare, bindless));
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
                        cx.images.observe_attachment_history(surface, layer, rect_to_taint(rect), evidence);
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
                capture_flag(visit, DEPTH_LOAD, part, Some(surface.base), None,
                    || depth_plane_load_proved(names.is_empty(), || cover == Some(true)));
            } else {
                visit.check(DEPTH_LOAD, part, Outcome::Unresolved("depth_read_rectangle_unavailable"), Some(surface.base));
            }
            if cover == Some(false) && !names.is_empty() && names.iter().all(|n| n == "read_before_write") {
                visit.check(DEPTH_LOAD, part, Outcome::Assumed { pass: true, proof: "producer_overwrites_same_depth_plane_layers_and_rectangle" }, Some(surface.base));
            }
        }
    }
}

const RESOLVE_RECORDING_EXTENT: DrawRule = DrawRule::new(
    "draw.resolve.recording_extent", "resolve_render_area_over_device",
    "VUID-VkRenderingInfo-pNext-07815 and VUID-VkRenderingInfo-pNext-07816",
);

pub(super) fn what_if_resolve_render_area(pair: &super::super::msaa::ResolvePair, limits: (u32, u32), proof: Option<&'static str>, visit: &mut DrawVisit<'_>) {
    let (w, h) = (pair.source.width, pair.source.height);
    // VkRenderingInfo: the render area extent plus its offset must fit maxFramebufferWidth/Height.
    // This resolve uses offset (0, 0) with one layer.
    let (pass, check) = SurveyPredicate::evaluate(RESOLVE_RECORDING_EXTENT,
        || framebuffer_fits((w, h), limits), |fit| *fit);
    visit.survey(check, 0, Some((u64::from(w) << 32) | u64::from(h)), None,
        proof.map(|proof| Outcome::Assumed { pass, proof }));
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

pub(super) fn what_if_resolve_views(src: &Result<(Surface, Option<super::super::images::ColorClearJob>), &'static str>, dst: &Result<Surface, &'static str>, visit: &mut DrawVisit<'_>) {
    for (part, failure) in [(0, src.as_ref().err()), (1, dst.as_ref().err())] {
        visit.named(RESOLVE_VIEW, part, Outcome::Exact(failure.is_none()), None, failure.copied().unwrap_or("-"));
    }
    let alias = match (src, dst) {
        (Ok((src, _)), Ok(dst)) => Outcome::Exact(src.image != dst.image),
        _ => Outcome::DrawDomain(Domain::ResolveImages),
    };
    if src.is_ok() && dst.is_ok() {
        visit.check(RESOLVE_ALIAS, 0, alias, None);
    } else {
        visit.guarded("source_and_destination_views_bind", |visit| visit.check(RESOLVE_ALIAS, 0, alias, None));
    }
}

pub(super) fn what_if_target_decode(result: &Result<(Targets, DsFacts), &'static str>, tainted: bool, visit: &mut DrawVisit<'_>) {
    let pass = result.is_ok();
    let outcome = if tainted { Outcome::DrawTainted { pass, evidence: "target_inputs_equal_actual_run_all_stage_and_register_inputs" } } else { Outcome::Exact(pass) };
    visit.named(TARGET_DECODE, 0, outcome, None, result.as_ref().err().copied().unwrap_or("-"));
}

pub(super) fn what_if_draw_result(result: &Result<Drawn, Skip>, tainted: bool, visit: &mut DrawVisit<'_>) {
    let reason = result.as_ref().err().map_or("-", |skip| skip.name);
    let detail = result.as_ref().err().and_then(|skip| skip.detail).map(u64::from);
    visit.named(NATIVE_DRAW, 0, Outcome::Exact(result.is_ok()), detail, reason);
    visit.check(NATIVE_TAINT, 0, Outcome::Exact(!tainted), None);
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
    let refusal = super::super::ring::IMAGE_TABLE_INDEX_OUT_OF_RANGE;
    if entries > tr::IMAGE_TABLE_MAX as usize {
        visit.check(STAGE_TABLE_SELECTION, part, Outcome::NotApplicable("table_extent_refused"), Some(res as u64));
    } else if let Some(offset) = byte_offset {
        capture_flag(visit, STAGE_TABLE_SELECTION, part, Some(u64::from(offset)), Some(refusal),
            || tr::image_table_index_in_bounds(offset, entries as u32));
    } else {
        visit.named(STAGE_TABLE_SELECTION, part, Outcome::DrawDomain(Domain::TableIndex { entries: entries as u32 }),
            Some(res as u64), refusal);
    }
}

fn what_if_zero(visit: &mut DrawVisit<'_>, count: Option<u32>) {
    if let Some(count) = count {
        capture_selector(visit, ZERO_WORK, 0, Some(u64::from(count)), "zero_work", || zero_draw_count(count));
    } else {
        visit.check(ZERO_WORK, 0, Outcome::ZeroDepends, None);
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
    use rdna::kernels::{draw_arg_index_end, draw_arg_instance, draw_arg_vertex};
    let first = raw[2];
    let vertex = if indexed { raw[3] } else { first };
    let instance = if indexed { raw[4] } else { raw[3] };
    visit_argument_zero(visit, INDIRECT_RECORD_VERTEX, vertex, draw_arg_vertex);
    let instance_zero = |visit: &mut DrawVisit<'_>| {
        visit_argument_zero(visit, INDIRECT_RECORD_INSTANCE, instance, |word| draw_arg_instance(true, word));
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
            visit.check(INDIRECT_RECORD_INDEX, 0, Outcome::DrawDomain(Domain::IndirectIndexEnd { limit, first: first.exact, count: count.exact }), None);
            if let Some((first, count)) = first.exact.or(first.tainted).zip(count.exact.or(count.tainted)) {
                visit.argument_check(INDIRECT_RECORD_INDEX, pack(first, count), draw_arg_index_end(first, count, limit), true);
            }
        }
    } else {
        visit.check(INDIRECT_RECORD_INDEX, 0, Outcome::NotApplicable("nonindexed_record"), None);
    }
}

fn visit_argument_zero(visit: &mut DrawVisit<'_>, rule: DrawRule, word: ArgumentWord, predicate: impl Fn(u32) -> rdna::kernels::DrawArgWitness) {
    if let Some(word) = word.exact {
        visit.argument_check(rule, u64::from(word), predicate(word), false);
    } else {
        // The resolver tests only word != 0 with require_zero fixed here.
        // Zero and all nonzero u32s are the two exhaustive equivalence classes.
        // Evaluate both through the resolver predicate; these carry no witness.
        let outcome = match (predicate(0).passed(), predicate(1).passed()) {
            (true, false) => wifdraw::mask(None, u32::MAX, 0),
            (same, other) if same == other => Outcome::Exact(same),
            _ => Outcome::Unresolved("indirect_zero_word_partition_changed"),
        };
        visit.check(rule, 0, outcome, None);
        if let Some(word) = word.tainted {
            visit.argument_check(rule, u64::from(word), predicate(word), true);
        }
    }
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
        capture_flag(visit, RANGE_ALIGN, part, Some(buf.offset), Some(alignment), || range_offset_aligned(buf.offset, align));
    } else {
        visit.named(RANGE_ALIGN, part, Outcome::MaskEqual { mask: align as u32 - 1, expected: 0 }, None, alignment);
    }
    let sub = cx.io.arena.submission(c.queue, c.submit);
    let _ = capture(Some(visit), RANGE_VERSION, part, Some(range.base), || {
        place_save_hole(cx.io.arena, sub, range).map_or(Ok(()), |kind| Err(save_kind_name(kind)))
    });
    let book = cx.unrun.book();
    if let Some(book) = book {
        visit.writer(RANGE_WRITER, part, range, book, writer, cx.io.rec.write_epoch());
    } else {
        visit.check(RANGE_WRITER, part, Outcome::NotApplicable("no_replay_writer_book"), None);
    }
    placed.ok()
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

fn observe_image(cx: &Ctx<'_>, raw: &[u32; 8], write: bool, read: bool, uses: ImageUses, evidence: &mut allwhy::Evidence, shadow: Option<&mut DrawVisit<'_>>) {
    cx.images.observe_texture(cx.io.arena, raw, write, uses, evidence);
    if !read { return; }
    let t = Tsharp::decode(raw);
    let (lo, hi) = if write { (t.base_level, t.base_level) } else { uses.reach.levels(t.base_level, t.last_level, t.min_lod) };
    let layers = super::super::images::texture_layers(raw);
    if let Ok(r) = super::super::images::texture_bytes(raw) {
        if cx.unrun.covers_memory(r) {
            observe_writers(cx, r, hole::READ_BEFORE_WRITE, evidence);
        }
    }
    if let Some(visit) = shadow { cx.images.what_if_read_view(t.base, lo, hi, layers, visit); }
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
    let topology_of = |n| ds::primitive(n).and_then(|p| match p {
        ds::Prim::Topology(_) => Ok(p),
        ds::Prim::Rect => Err(refusal::RECT_LIST),
    });
    let rule = state_rule("draw.state.topology");
    let (primitive, proof) = SurveyPredicate::evaluate(rule, || topology_of(prim), Result::is_ok);
    if let Some(visit) = &mut shadow {
        if regs.proven_addr(0x30908) {
            visit.survey(proof, 0, Some(u64::from(prim)), None, None);
        } else {
            visit.check(rule, 0, wifdraw::field(None, 64, |n| topology_of(n).is_ok()), Some(u64::from(prim)));
        }
    }
    let topology = match primitive {
        Ok(ds::Prim::Topology(t)) => Some(t),
        Ok(ds::Prim::Rect) => unreachable!("rectangle list was refused"),
        Err(name) => {
            evidence.failure(name);
            None
        }
    };
    let mode = ctx(regs, 0x28814);
    let polygon_rule = state_rule("draw.state.polygon");
    let (polygon, proof) = SurveyPredicate::evaluate(polygon_rule, || ds::polygon_mode(mode, false), Result::is_ok);
    let separate_faces = ds::faces_differ(regs, mode, t.depth.map(|d| d.format));
    if let Some(visit) = &mut shadow {
        if matches!(polygon, Err(ds::refusal::POLYGON_FACES)) && separate_faces {
            visit.check(polygon_rule, 0, Outcome::Unresolved("face_order_and_stage_writes_required"), None);
        } else {
            visit.survey(proof, 0, Some(u64::from(mode)), polygon.as_ref().err().copied(), None);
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
            let result = capture(shadow.as_deref_mut(), state_rule($id), $part, None, || $check);
            observe_result(result, evidence);
        }};
    }
    if let Some((ty, polygon)) = topology.zip(polygon) {
        record!("draw.state.point_size", 0, ds::points(ty, polygon, ctx(regs, 0x2881c), ctx(regs, 0x28a00), ctx(regs, 0x28a04)));
        record!("draw.state.vertex_outputs", 0, ds::vs_out_outputs(ctx(regs, 0x2881c), polygon == vk::PolygonMode::FILL));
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
    let (failed, proof) = SurveyPredicate::evaluate(rule, || {
        let mut first = None;
        let _ = ds::assembly_checks(mode, ctx(regs, 0x28200), ctx(regs, 0x2881c), ctx(regs, 0x28b94), ctx(regs, 0x2820c), lines.unwrap_or(false), |name| {
            first.get_or_insert(name);
            evidence.failure(name);
            Ok(())
        });
        first
    }, Option::is_none);
    if let Some(visit) = &mut shadow {
        if failed.is_some() || lines.is_some() {
            visit.survey(proof, 0, None, failed, None);
        } else {
            visit.check(rule, 0, Outcome::Unresolved("stroke_assembly_depends_on_primitive"), None);
        }
    }
    if let Some(lines) = lines {
        record!("draw.state.line_mode", 0, ds::line_mode(ctx(regs, 0x28bdc), lines));
        record!("draw.state.line_width", 0, ds::line_width(ctx(regs, 0x28a08), lines));
    } else {
        if let Some(visit) = &mut shadow {
            for id in ["draw.state.line_mode", "draw.state.line_width"] {
                visit.check(state_rule(id), 0, Outcome::Unresolved("topology_or_polygon_unproved"), None);
            }
        }
        evidence.unevaluated("line_width_and_mode:topology_or_polygon_mode");
    }
    record!("draw.state.shader_control", 0, ds::shader_control(ctx(regs, 0x2880c)));
    ds::observe_raster(regs, lines, points, t.raster.samples > 1, evidence);
    if let Some(visit) = &mut shadow {
        match lines.zip(points) {
            Some((lines, points)) => {
                let _ = capture(Some(visit), state_rule("draw.state.raster_registers"), 0, None,
                    || ds::raster_registers_ms(regs, lines, points, t.raster.samples > 1));
            }
            None => visit.check(state_rule("draw.state.raster_registers"), 0, Outcome::Unresolved("topology_or_polygon_unproved"), None),
        }
    }
    let dctl = ctx(regs, 0x28800);
    record!("draw.state.depth_bounds", 0, ds::depth_bounds(dctl, ctx(regs, 0x28020), ctx(regs, 0x28024)));
    record!("draw.state.depth_bias", 0, ds::depth_bias(regs, mode, false, t.depth.map(|d| d.format)));
    let stencil_dctl = (dctl & !8) | (u32::from(targets::tests_can_reject(dctl, t).bounds) << 3);
    record!("draw.state.stencil", 0, ds::stencil(stencil_dctl, targets::stencil_control(regs), facts.refm, facts.refm_bf, facts.s_test, facts.z_test));
    record!("draw.state.sample_mask", 0, ds::sample_mask(ctx(regs, 0x28c38), ctx(regs, 0x28c3c)));
    record!("draw.state.alpha_to_coverage", 0, ds::alpha_to_coverage(ctx(regs, 0x28b70)));

    let clip = ctx(regs, 0x28810);
    let range_free = t.depth.is_none_or(|d| matches!(d.format, vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT));
    let view = |n| ds::viewport(ctx(regs, 0x28818), ds::viewport_words(regs, n), range_free, ds::clip_negative_one(clip));
    let (low, high) = (ctx(regs, 0x282d0), ctx(regs, 0x282d4));
    let viewport = capture(shadow.as_deref_mut(), state_rule("draw.state.viewport"), 0, None, || view(0));
    let clamp = match viewport {
        Ok(v) => {
            let depth = [v[4], v[5]];
            record!("draw.state.clip_volume", 0, ds::clip_volume(clip, ctx(regs, 0x2800c), low, high, depth));
            let clamp = ds::clamp_range(clip, low, high, depth);
            let (fits, proof) = SurveyPredicate::evaluate(state_rule("draw.state.clamp_range"),
                || clamp_range_fits(range_free, clamp), |fits| *fits);
            if let Some(visit) = &mut shadow {
                visit.survey(proof, 0, None, Some(ds::refusal::CLAMP_RANGE), None);
            }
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
            let viewport = capture(shadow.as_deref_mut(), state_rule("draw.state.viewport"), n as u8, None, || view(n));
            let rule = state_rule("draw.state.viewport_clamp");
            if let Some(visit) = &mut shadow && (viewport.is_err() || clamp.is_none()) {
                visit.named(rule, n as u8, Outcome::Unresolved("viewport_depth_range_absent"), None, ds::refusal::VS_OUT_VIEWPORT_CLAMP);
            }
            match (viewport, clamp) {
                (Ok(v), Some(clamp)) => {
                    let (matches, proof) = SurveyPredicate::evaluate(rule,
                        || ds::viewport_clamp_matches(clip, ctx(regs, 0x282d0 + 8 * n), ctx(regs, 0x282d4 + 8 * n), [v[4], v[5]], clamp),
                        |matches| *matches);
                    if let Some(visit) = &mut shadow {
                        visit.survey(proof, n as u8, None, Some(ds::refusal::VS_OUT_VIEWPORT_CLAMP), None);
                    }
                    if !matches {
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

    let logic = capture(shadow.as_deref_mut(), state_rule("draw.state.logic_operation"), 0, None,
        || ds::logic_op((ctx(regs, 0x28808) >> 16) & 0xff));
    let mut rop_slots = (false, false);
    for (i, slot) in t.colors.iter().enumerate() {
        let Some(slot) = slot else { continue };
        let control = ctx(regs, 0x28780 + 4 * i as u32);
        let blend = !blend_disabled(control);
        if blend && !super::super::targetstate::slot_bypasses_blend(ctx(regs, 0x28c70 + 0x3c * i as u32)) {
            let equation = capture(shadow.as_deref_mut(), state_rule("draw.state.blend_equation"), i as u8, None,
                || tables::blend_equation(control).map_err(|_| refusal::BLEND_UNSUPPORTED));
            if equation.is_err() { evidence.failure(refusal::BLEND_UNSUPPORTED); }
            let rule = state_rule("draw.state.blend_offer");
            let (offered, proof) = SurveyPredicate::evaluate(rule, || blend_offer(slot.format), |value| *value == Some(true));
            if let Some(visit) = &mut shadow {
                if offered.is_some() {
                    visit.survey(proof, i as u8, None, Some(ds::refusal::BLEND_FORMAT), None);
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
        if matches!(logic, Ok(Some(_))) && sel.mask(i) != 0 {
            if control & (1 << 31) == 0 {
                rop_slots.0 = true;
                if let Some(visit) = &mut shadow {
                    capture_flag(visit, state_rule("draw.state.logic_blend"), i as u8, None, Some(ds::refusal::LOGIC_OP_BLEND), || !blend);
                    capture_flag(visit, state_rule("draw.state.logic_format"), i as u8, None, Some(ds::refusal::LOGIC_OP_FLOAT), || ds::takes_logic_op(slot.format));
                }
                if blend { evidence.failure(ds::refusal::LOGIC_OP_BLEND); }
                if !ds::takes_logic_op(slot.format) { evidence.failure(ds::refusal::LOGIC_OP_FLOAT); }
            } else {
                rop_slots.1 = true;
            }
        }
    }
    if let Some(visit) = &mut shadow {
        capture_flag(visit, state_rule("draw.state.logic_mixed_slots"), 0, None,
            Some(ds::refusal::LOGIC_OP_SLOTS), || logic_slots_compatible(rop_slots));
    }
    if !logic_slots_compatible(rop_slots) { evidence.failure(ds::refusal::LOGIC_OP_SLOTS); }
    observe_result(logic, evidence);
}
