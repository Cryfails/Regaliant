//! The replay's report of every reason a refused draw fails for on its own (`holes-<i>.txt`, `also:`). Report only: it
//! reads what the lane decides with, through the same functions where there is one, and changes nothing the walk does.
//!
//! Each check runs by itself, not behind the first refusal. A check that needs an input a failed one left unknown (the
//! stages that did not prepare, targets that did not decode, a program the store does not hold) is not run: the input is
//! named `unknown:<input>` and nothing is guessed in its place. Reasons that depend on a command that did not run are
//! marked as cascade ones (`*`).

use super::*;
use crate::gpu::native_frame::issue::seam::{Reason, Reasons};

impl DrawLane {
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
        let direct = matches!(c.opcode, op::DRAW_INDEX_AUTO | op::DRAW_INDEX_OFFSET_2 | op::DRAW_INDEX_2);
        let indirect = matches!(c.opcode, op::DRAW_INDEX_INDIRECT | op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDIRECT | op::DRAW_INDIRECT_MULTI);
        if !direct && !indirect {
            out.push(Reason::own(refusal::DRAW_OPCODE_UNSUPPORTED));
            return;
        }
        if c.predicated {
            out.push(Reason::own(refusal::DRAW_PREDICATED));
        }
        let shader = targets::ctx(regs, 0x2880C);
        let fixed_resolve = (targets::ctx(regs, 0x28808) >> 4) & 7 == targets::CB_MODE_RESOLVE;
        let pops = targets::pops_request(shader).and_then(|request| {
            if fixed_resolve { Ok(targets::PopsForm::Off) } else { request.resolve(|| self.dev.pixel_interlock()) }
        });
        if let Err(name) = pops {
            // Reasons::of also collapses this name when target decode reports it independently.
            out.push(Reason::own(name));
        }
        // The packet: what the draw issues, with its ranges placed. A packet that does not plan leaves the ranges unknown.
        let mut issue: Option<Issue> = None;
        let mut ranges_unknown = false;
        match c.opcode {
            op::DRAW_INDEX_AUTO => match c.payload.first() {
                None => out.push(Reason::own(refusal::DRAW_OPCODE_UNSUPPORTED)),
                Some(0) => return,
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
            if tgt.attachless.is_some_and(|(w, h)| w > self.dev.max_framebuffer().0 || h > self.dev.max_framebuffer().1) {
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
                    if program.ps_tests_declare != targets::tests_declare_of(targets::ctx(regs, 0x2880C), p.writes_memory == Some(true), early_and_late) {
                        out.push(Reason::own(targets::refusal::PS_SHADER_CONTROL_DIFFERS));
                    }
                    if let Ok(form) = pops {
                        if program.ps_pops_interlock != (form == targets::PopsForm::Interlock) {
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
                let reads = reads::reads_of(state, tgt, sel);
                if reads.any() {
                    let rect = reads::rect_of(state);
                    let mut refused = false;
                    for (i, why) in reads.color.iter().enumerate() {
                        let (Some(_), Some(t)) = (why, tgt.colors[i]) else { continue };
                        if !cx.images.start_holes(t.base).is_empty() && !self.wrote.covers(t.base, reads::Plane::Color, reads::view_word(regs, reads::Plane::Color, i as u32), rect) {
                            refused = true;
                        }
                    }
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
}

// The run-all visitors use the command's original inputs and the stages actually prepared by the lane.
// They do not use the legacy survey's mutable planning calls or its counter and log sinks.
impl DrawLane {
    pub(super) fn observe_prefix(&self, at: &At, c: &CommandCtx<'_>, cx: &Ctx<'_>, evidence: &mut allwhy::Evidence) -> bool {
        let indexed = super::super::regs::regvalid::indexed_geometry(c.opcode);
        if !matches!(c.opcode, op::DRAW_INDEX_AUTO | op::DRAW_INDEX_2 | op::DRAW_INDEX_OFFSET_2 | op::DRAW_INDIRECT
            | op::DRAW_INDEX_INDIRECT | op::DRAW_INDIRECT_MULTI | op::DRAW_INDEX_INDIRECT_MULTI) {
            evidence.failure(refusal::DRAW_OPCODE_UNSUPPORTED);
            return false;
        }
        if c.predicated {
            evidence.failure(refusal::DRAW_PREDICATED);
        }
        let regs = c.regs;
        super::super::regs::regvalid::observe_draw(regs, c.opcode, evidence);
        if !c.num_instances_set {
            evidence.failure(refusal::NUM_INSTANCES_UNSET);
        }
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
                        cx.images.observe_target(&cx.io, regs, Some(slot), None, evidence);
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
        let index = |base: u64, offset: u64, count: u64, width: u64, name, evidence: &mut allwhy::Evidence| {
            if base % width != 0 {
                evidence.failure(refusal::INDEX_BASE_MISALIGNED);
            }
            observe_restart(regs, width, evidence);
            if let Some(base) = base.checked_add(offset * width) {
                observe_range(cx, sub, GuestRange { base, len: count * width }, width, refusal::INDEX_BASE_MISALIGNED, name, evidence);
            } else {
                evidence.failure(hole::ARENA_GAP);
            }
        };
        match c.opcode {
            op::DRAW_INDEX_AUTO => c.payload.first().is_none_or(|&count| count != 0),
            op::DRAW_INDEX_2 | op::DRAW_INDEX_OFFSET_2 => {
                let in_packet = c.opcode == op::DRAW_INDEX_2;
                let width = index_width(evidence);
                let count = c.payload.get(initiator - 1).copied().map(u64::from);
                let offset = if in_packet { Some(0) } else { c.payload.get(1).copied().map(u64::from) };
                let base = if in_packet {
                    c.payload.get(1).zip(c.payload.get(2)).map(|(&lo, &hi)| u64::from(lo) | u64::from(hi) << 32)
                } else {
                    Some(c.index_base)
                };
                if let Some(((count, offset), max)) = count.zip(offset).zip(c.payload.first()) {
                    if count + offset > u64::from(*max) {
                        evidence.failure(refusal::INDEX_PAST_MAX_SIZE);
                    }
                } else {
                    evidence.unevaluated("draw_index_max_size:packet");
                }
                if count == Some(0) {
                    if let Some((base, width)) = base.zip(width) {
                        if base % width != 0 { evidence.failure(refusal::INDEX_BASE_MISALIGNED); }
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
                if c.payload.get(1).is_some_and(|&v| v != 0)
                    || c.payload.get(2).is_some_and(|v| *v != 0 && !(GS_USER_DATA..GS_USER_DATA + 32).contains(v))
                {
                    evidence.failure(refusal::INDIRECT_SGPR_LOCS);
                }
                let base = if c.bases_unknown & 1 == 0 {
                    c.payload.first().and_then(|&offset| {
                        match c.draw_indirect_base.checked_add(u64::from(offset)) {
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
                        if flags & 0xffff != 0 || (indexed && flags & (1 << 28) != 0) {
                            evidence.failure(refusal::INDIRECT_SGPR_LOCS);
                        }
                        if !indexed && flags & (1 << 28) != 0 { evidence.failure(refusal::MULTI_RESERVED_BITS); }
                        if flags & (1 << 31) != 0 { evidence.failure(refusal::MULTI_DRAW_INDEX); }
                        if flags & (1 << 27) != 0 { evidence.failure(refusal::MULTI_USE_VGPRS); }
                        if flags & (1 << 30) != 0 {
                            if !self.dev.has_draw_indirect_count() {
                                evidence.failure(refusal::DRAW_INDIRECT_COUNT_UNAVAILABLE);
                            }
                            if c.payload.get(5).is_some_and(|v| v & 3 != 0) {
                                evidence.failure(refusal::INDIRECT_ARGS_MISALIGNED);
                            }
                            if let Some((&lo, &hi)) = c.payload.get(5).zip(c.payload.get(6)) {
                                if c.payload.get(4).is_some_and(|&count| count != 0) {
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
                        if count > caps.max_indirect_count.max(1) {
                            evidence.failure(refusal::MULTI_DRAW_INDIRECT_UNAVAILABLE);
                        }
                        if count > 1 && (stride % 4 != 0 || u64::from(stride) < record) {
                            evidence.failure(refusal::MULTI_STRIDE);
                        }
                        (count, if count > 1 { stride } else { record as u32 })
                    })
                } else {
                    Some((1, record as u32))
                };
                if !caps.draw_indirect_first_instance {
                    evidence.failure(refusal::INDIRECT_FIRST_INSTANCE_UNAVAILABLE);
                }
                if let Some((base, (count, stride))) = base.zip(shape) {
                    let len = u64::from(count - 1) * u64::from(stride) + record;
                    observe_range(cx, sub, GuestRange { base, len }, 4, refusal::INDIRECT_ARGS_MISALIGNED, refusal::INDIRECT_ARGS_UNRUN_WRITER, evidence);
                } else {
                    evidence.unevaluated("draw_indirect_arguments:packet_or_base");
                }
                if indexed {
                    if c.index_count == 0 {
                        evidence.failure(refusal::BUFFER_EMPTY);
                    } else if let Some(width) = index_width(evidence) {
                        index(c.index_base, 0, u64::from(c.index_count), width, refusal::INDEX_UNRUN_WRITER, evidence);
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

    pub(super) fn observe_stages(&self, at: &At, c: &CommandCtx<'_>, cx: &Ctx<'_>, pair: &StagePair, strict_inputs: bool, evidence: &mut allwhy::Evidence) {
        let regs = c.regs;
        if !strict_inputs {
            Self::unknown_stages(evidence, "stage_stand_in");
            targets::observe_geometry(regs, None, &crate::gpu::offer_modes::current(), evidence);
            return;
        }
        let sel = ColorSelect::of(regs, pair.pixel.as_ref().map_or(0, |p| p.mrt_mask));
        let modes = crate::gpu::offer_modes::current();
        targets::observe_geometry(regs, Some(sel), &modes, evidence);
        let indexed = super::super::regs::regvalid::indexed_geometry(c.opcode);
        let indirect = matches!(c.opcode, op::DRAW_INDEX_INDIRECT | op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDIRECT | op::DRAW_INDIRECT_MULTI);
        observe_result(instance_slot_for(indirect, pair), evidence);
        if indirect {
            if let Some(&loc) = c.payload.get(2) {
                observe_result(indirect_slot(pair, loc), evidence);
            }
        }
        if c.opcode == op::DRAW_INDEX_2 && pair.vertex.fetch.names_instance_id() != Ok(false) {
            if let Some(table) = c.instance_ids.filter(|&table| table != 0) {
                let _ = self.instance_id_table_checks(pair, table, |name| {
                    evidence.failure(name);
                    Ok(())
                });
                observe_range(cx, cx.io.arena.submission(at.queue, at.submit), GuestRange { base: table, len: u64::from(c.num_instances) * 4 },
                    4, refusal::MULTI_INSTANCED_IDS_MISALIGNED, refusal::UNRUN_WRITER_READ, evidence);
            }
        }
        let mut pixel_invoked = None;
        match targets::decode_with(regs, sel, &modes) {
            Ok((t, facts)) => {
                observe_result(super::super::msaa::sample_shading_offered(t.raster.per_sample, self.dev.caps()), evidence);
                if let Some(p) = &pair.pixel {
                    pixel_invoked = Some(!targets::ps_no_consumer(targets::ctx(regs, 0x2880c), targets::ctx(regs, 0x28b70), &facts, t.color_count() > 0));
                    observe_result(targets::ps_draw_of(regs, &facts, &t, p.writes_memory, modes.early_and_late), evidence);
                }
                observe_draw_state(regs, &t, &facts, sel, evidence);
                let state = match state_of_faces_with::<true>(regs, &t, &facts, sel, indexed, None) {
                    Err(super::super::drawstate::refusal::POLYGON_FACES) => state_of_faces_with::<true>(regs, &t, &facts, sel, indexed, Some(super::super::drawstate::FRONT_FACES_ONLY)),
                    result => result,
                };
                match state {
                    Ok(state) => {
                    if state.scissors_empty() {
                        return;
                    }
                    if t.attachless.is_some_and(|(w, h)| { let (mw, mh) = self.dev.max_framebuffer(); w > mw || h > mh }) {
                        evidence.failure(targets::refusal::ATTACHLESS_AREA_OVER_DEVICE);
                    }
                    }
                    Err(name) => evidence.reason(Reason::own(name)),
                }
                if super::super::regs::regvalid::draw(regs, c.opcode).is_ok() {
                    for target in t.colors.iter().flatten() {
                        cx.images.observe_target(&cx.io, regs, Some(u32::from(target.slot)), None, evidence);
                    }
                    if t.depth.is_some() {
                        let custom = matches!(t.raster.locations, super::super::msaa::Locations::Custom { .. });
                        cx.images.observe_target(&cx.io, regs, None, Some(custom), evidence);
                    }
                } else {
                    evidence.unevaluated("draw_target_bindings:register_proof");
                }
            }
            Err(name) => {
                evidence.failure(name);
                evidence.unevaluated("draw_state:target_decode");
                evidence.unevaluated("draw_attachment_load:target_decode");
            }
        }
        let sub = cx.io.arena.submission(at.queue, at.submit);
        self.observe_stage_items(cx, sub, &pair.vertex, "vertex", evidence);
        if let Some(p) = &pair.pixel {
            match pixel_invoked {
                Some(true) => self.observe_stage_items(cx, sub, p, "pixel", evidence),
                Some(false) => {}
                None => evidence.unevaluated("draw_pixel_resources:pixel_invocation"),
            }
        }
    }

    fn observe_stage_items(&self, cx: &Ctx<'_>, sub: Option<u32>, io: &StageIo, stage: &str, evidence: &mut allwhy::Evidence) {
        let mut known = true;
        for &(base, len) in &io.reads {
            let r = GuestRange { base, len };
            if cx.unrun.covers(r) {
                observe_writers(cx, r, refusal::UNRUN_WRITER_READ, evidence);
                known = false;
            }
            if let Some(kind) = super::super::guest::unversioned_save_hole(cx.io.arena, sub, r) {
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
            return;
        }
        if !io.gpu_loads.is_empty() || !io.gpu_res.is_empty() {
            evidence.unevaluated(format!("draw_{stage}_resources:device_selected_words"));
        }
        let items = match io.items() {
            Ok(items) => io.cpu_items(items),
            Err(name) => {
                evidence.failure(name);
                evidence.unevaluated(format!("draw_{stage}_resources:items"));
                return;
            }
        };
        for item in items {
            match item {
                Item::Buffer { res, .. } | Item::Address { res } | Item::Formatted { res } => match io.buffer(res) {
                    Ok((r, ..)) if r.len != 0 => {
                        if io.is_read(res) {
                            cx.images.observe_guest_sync_range(cx.io.arena, r, evidence);
                        }
                        observe_result(cx.io.arena.locate(r), evidence);
                        if io.is_read(res) && cx.unrun.covers(r) {
                            observe_writers(cx, r, refusal::UNRUN_WRITER_READ, evidence);
                        }
                    }
                    Ok(_) if !matches!(item, Item::Address { .. }) && !self.dev.null_descriptors() => evidence.failure(refusal::BUFFER_EMPTY),
                    Ok(_) => {}
                    Err(name) => {
                        evidence.failure(name);
                        evidence.unevaluated(format!("draw_{stage}_buffer:{res}:descriptor"));
                    }
                },
                Item::Image { res, .. } | Item::StorageImage { res, .. } => {
                    let write = matches!(item, Item::StorageImage { .. });
                    if write && stage == "vertex" {
                        evidence.failure(refusal::STORAGE_IMAGE_VERTEX);
                    }
                    let raw = if write { io.storage_texture(res) } else { io.texture(res) };
                    match raw {
                        Ok(raw) => observe_image(cx, &raw, write, !write || io.is_read(res), io.image_uses_of(res), evidence),
                        Err(name) => {
                            evidence.failure(name);
                            evidence.unevaluated(format!("draw_{stage}_image:{res}:descriptor"));
                        }
                    }
                }
                Item::ImageTable { res, .. } => match io.table(res) {
                    Ok(entries) => {
                        observe_result(super::super::bindless::table_gate(entries.len().min(tr::IMAGE_TABLE_LEN as usize) as u64), evidence);
                        // These entries are selected by the GPU. A bad unused entry is not a command refusal.
                        if !entries.is_empty() {
                            evidence.unevaluated(format!("draw_{stage}_image_table:{res}:selected_entry"));
                        }
                    }
                    Err(name) => {
                        evidence.failure(name);
                        evidence.unevaluated(format!("draw_{stage}_image_table:{res}:rows"));
                    }
                },
                Item::Sampler { res, .. } | Item::CompareSampler { res, .. } => match io.sampler(res) {
                    Ok(_) => {}
                    Err(name) => {
                        evidence.failure(name);
                        evidence.unevaluated(format!("draw_{stage}_sampler:{res}:descriptor"));
                    }
                },
                _ => {}
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn observe_bound_program(&self, c: &CommandCtx<'_>, cx: &Ctx<'_>, pair: &StagePair, program: &GraphicsProgram, tgt: &Targets, facts: &DsFacts, state: &EmitState, back: Option<&EmitState>, issue: &Issue, shaders: GraphicsShaders, pops: targets::PopsForm, evidence: &mut allwhy::Evidence) {
        let sub = cx.io.arena.submission(c.queue, c.submit);
        let stage_unproved = |io: &StageIo| io.reads.iter().any(|&(base, len)| {
            let range = GuestRange { base, len };
            cx.unrun.covers(range) || super::super::guest::unversioned_save_hole(cx.io.arena, sub, range).is_some()
        });
        if cx.unrun.tainted_now() || stage_unproved(&pair.vertex) || pair.pixel.as_ref().is_some_and(stage_unproved) {
            evidence.unevaluated("draw_bindings:strict_stage_inputs");
            return;
        }
        state.observe_validation(self.dev.caps(), shaders, |name| evidence.failure(name));
        if let Some(back) = back {
            back.observe_validation(self.dev.caps(), shaders, |name| evidence.failure(name));
        }
        if !program.bindless && [Some(&pair.vertex), pair.pixel.as_ref()].into_iter().flatten().any(|io| io.ring_bound) {
            evidence.failure(refusal::STAGE_RING_NOT_IN_PROGRAM);
        }
        if program.pixel.is_some() != (pair.pixel.is_some() || pair.pixel_off.is_some()) {
            evidence.failure(refusal::STORE_BINDINGS_DIFFER);
        }
        let jobs = [Some(&pair.vertex), pair.pixel.as_ref()].into_iter().flatten().map(|io| io.gpu_loads.len() + io.gpu_res.len()).sum::<usize>()
            + usize::from(matches!(issue, Issue::Indirect { .. } | Issue::Indexed { ids: Some(_), .. }));
        if jobs > resolve::MAX_JOBS { evidence.failure(resolve::refusal::TOO_MANY); }
        if jobs != 0 && cx.ring == 0 { evidence.failure(resolve::refusal::NO_RING); }
        for (kind, io) in [(GfxStage::Vertex, Some(&pair.vertex)), (GfxStage::Pixel, pair.pixel.as_ref())] {
            let Some(io) = io else { continue };
            let ps = if kind == GfxStage::Pixel {
                match targets::ps_draw_of(c.regs, facts, tgt, io.writes_memory, crate::gpu::offer_modes::current().early_and_late) {
                    Ok(ps) if ps.no_stage => continue,
                    Ok(ps) => Some(ps.order),
                    Err(name) => {
                        evidence.failure(name);
                        evidence.unevaluated("pixel_storage_test_order:shader_memory_writes");
                        None
                    }
                }
            } else {
                None
            };
            match io.items() {
                Ok(items) => {
                    observe_result(check_program(program, kind, &items), evidence);
                    if items.iter().any(|item| matches!(item, Item::StorageImage { .. })) || stores_gpu_image(io) {
                        if kind == GfxStage::Vertex {
                            evidence.failure(refusal::STORAGE_IMAGE_VERTEX);
                        } else {
                            let _ = pixel_storage_checks(c.regs, tgt, program.ps_early_tests, ps, |name| {
                                evidence.failure(name);
                                Ok(())
                            });
                        }
                    }
                    self.observe_samplers(cx, io, program.bindless, io.cpu_items(items), evidence);
                }
                Err(name) => evidence.failure(name),
            }
        }
        if let Some(p) = &pair.pixel {
            let shader = targets::ctx(c.regs, targets::DB_SHADER_CONTROL);
            let modes = crate::gpu::offer_modes::current();
            if let Some(writes) = p.writes_memory {
                if program.ps_tests_declare != targets::tests_declare_of(shader, writes, modes.early_and_late) {
                    evidence.failure(targets::refusal::PS_SHADER_CONTROL_DIFFERS);
                }
            } else {
                evidence.unevaluated("pixel_test_order:shader_memory_writes");
            }
            if program.ps_pops_interlock != (pops == targets::PopsForm::Interlock) {
                evidence.failure(targets::refusal::PS_SHADER_CONTROL_DIFFERS);
            }
            observe_result(targets::pops_delivery(c.regs, program.pops_delivery_mask), evidence);
        }
        if pair.pixel_off.is_none() {
            let bound: [Option<vk::Format>; 8] = std::array::from_fn(|i| tgt.colors[i].map(|c| c.format));
            if let Err(reason) = crate::gpu::native_pass::direct::store_client::check_mrt_classes(&program.mrt, &bound) {
                evidence.failure(reason.name());
            }
        }
    }

    fn observe_samplers(&self, cx: &Ctx<'_>, io: &StageIo, bindless: bool, items: Vec<Item>, evidence: &mut allwhy::Evidence) {
        for item in items {
            let res = match item {
                Item::Sampler { res, .. } | Item::CompareSampler { res, .. } => res,
                _ => continue,
            };
            let compare = matches!(item, Item::CompareSampler { .. });
            let words = match io.sampler(res) {
                Ok(words) => words,
                Err(name) => { evidence.failure(name); continue; }
            };
            let check = |uses, evidence: &mut allwhy::Evidence| {
                if let Some(name) = cx.images.survey_sampler_compare(&words, compare, uses) {
                    evidence.failure(name);
                }
            };
            if io.paired(bindless, res) {
                for pair in io.pairs.iter().filter(|p| p.smp == res) {
                    match io.pair_uses(pair) {
                        Ok(uses) => {
                            for (_, row) in uses { check(row, evidence); }
                        }
                        Err(name) => {
                            // A failed pair's dependencies do not prevent another independent pair from being decoded.
                            evidence.failure(name);
                        }
                    }
                }
            } else {
                match io.uses_of(res, compare, bindless) {
                    Ok(uses) => check(uses, evidence),
                    Err(name) => evidence.failure(name),
                }
            }
        }
    }

    pub(super) fn observe_attachment_load(&self, cx: &Ctx<'_>, regs: &Regs, reads: &reads::Reads, rect: Option<reads::Rect>, state: &EmitState, evidence: &mut allwhy::Evidence) {
        let group = self.group.as_ref().expect("a group is open");
        let logic_reads = state.logic_op.is_some_and(|op| !matches!(op, vk::LogicOp::CLEAR | vk::LogicOp::COPY | vk::LogicOp::COPY_INVERTED | vk::LogicOp::SET));
        let Some(rect) = rect else {
            if reads.any() || logic_reads {
                evidence.unevaluated("draw_attachment_load:read_rectangle");
            }
            return;
        };
        for (i, why) in reads.color.iter().enumerate() {
            let Some(Some(s)) = group.colors.get(i) else { continue };
            if state.rasterizer_discard || !color_enabled(state.colors[i].write_mask.as_raw() as u8, s) || !(why.is_some() || logic_reads) {
                continue;
            }
            let first = group.targets.colors[i].expect("bound colour slot").slices.0;
            for layer in first..first + group.targets.layered.unwrap_or(1) {
                cx.images.observe_attachment_history(s, layer, rect_to_taint(rect), evidence);
                for h in cx.images.color_attachment_holes(s, layer, rect_to_taint(rect)) {
                    if h.name == hole::READ_BEFORE_WRITE {
                        let writers = cx.images.observed_refused_writers(s.base, 0, 0, (layer, 1));
                        if writers.is_empty() && !cx.images.observed_attachment_refused(s.base, layer) {
                            // The book also uses READ_BEFORE_WRITE for a named frame-start hole.
                            evidence.failure(h.name);
                        } else {
                            evidence.dependency(h.name, writers);
                        }
                    } else if h.name == super::super::images::name::CARRY_INCOMPLETE {
                        let writers = cx.images.observed_carried_writers(s.base, 0, 0, (layer, 1));
                        if writers.is_empty() {
                            evidence.failure(h.name);
                        } else {
                            evidence.carried(h.name, writers);
                        }
                    } else {
                        evidence.failure(h.name);
                    }
                }
            }
        }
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
}

fn observe_result<T>(result: Result<T, &'static str>, evidence: &mut allwhy::Evidence) {
    if let Err(name) = result { evidence.failure(name); }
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
    cx.images.observe_guest_sync_range(cx.io.arena, range, evidence);
    match cx.io.arena.locate(range) {
        Ok(buf) if buf.offset % align != 0 => evidence.failure(alignment),
        Ok(_) => {}
        Err(name) => {
            evidence.failure(name);
            evidence.unevaluated(format!("{alignment}:arena_offset"));
        }
    }
    if let Some(kind) = super::super::guest::unversioned_save_hole(cx.io.arena, sub, range) {
        evidence.failure(save_kind_name(kind));
    }
    if cx.unrun.covers(range) {
        observe_writers(cx, range, writer_reason, evidence);
    }
}

fn observe_image(cx: &Ctx<'_>, raw: &[u32; 8], write: bool, read: bool, uses: ImageUses, evidence: &mut allwhy::Evidence) {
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
    cx.images.observe_image_reads(t.base, lo, hi, layers, evidence);
}

fn observe_draw_state(regs: &Regs, t: &Targets, facts: &DsFacts, sel: ColorSelect, evidence: &mut allwhy::Evidence) {
    use super::super::drawstate as ds;
    use targets::ctx;
    let prim = regs.get(Space::Uc, 0x242) & 0x3f;
    let topology = match ds::primitive(prim) {
        Ok(ds::Prim::Topology(t)) => Some(t),
        Ok(ds::Prim::Rect) => {
            evidence.failure(refusal::RECT_LIST);
            None
        }
        Err(name) => {
            evidence.failure(name);
            None
        }
    };
    let mode = ctx(regs, 0x28814);
    let polygon = ds::polygon_mode(mode, false);
    let separate_faces = ds::faces_differ(regs, mode, t.depth.map(|d| d.format));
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
    if let Some((ty, polygon)) = topology.zip(polygon) {
        observe_result(ds::points(ty, polygon, ctx(regs, 0x2881c), ctx(regs, 0x28a00), ctx(regs, 0x28a04)), evidence);
        observe_result(ds::vs_out_outputs(ctx(regs, 0x2881c), polygon == vk::PolygonMode::FILL), evidence);
    } else {
        evidence.unevaluated("point_size:topology_or_polygon_mode");
        evidence.unevaluated("vertex_edge_flag:polygon_mode");
    }
    let _ = ds::assembly_checks(mode, ctx(regs, 0x28200), ctx(regs, 0x2881c), ctx(regs, 0x28b94), ctx(regs, 0x2820c), lines.unwrap_or(false), |name| {
        evidence.failure(name);
        Ok(())
    });
    if let Some(lines) = lines {
        observe_result(ds::line_mode(ctx(regs, 0x28bdc), lines), evidence);
        observe_result(ds::line_width(ctx(regs, 0x28a08), lines), evidence);
    } else {
        evidence.unevaluated("line_width_and_mode:topology_or_polygon_mode");
    }
    observe_result(ds::shader_control(ctx(regs, 0x2880c)), evidence);
    ds::observe_raster(regs, lines, points, t.raster.samples > 1, evidence);
    let dctl = ctx(regs, 0x28800);
    observe_result(ds::depth_bounds(dctl, ctx(regs, 0x28020), ctx(regs, 0x28024)), evidence);
    observe_result(ds::depth_bias(regs, mode, false, t.depth.map(|d| d.format)), evidence);
    let stencil_dctl = (dctl & !8) | (u32::from(targets::tests_can_reject(dctl, t).bounds) << 3);
    observe_result(ds::stencil(stencil_dctl, targets::stencil_control(regs), facts.refm, facts.refm_bf, facts.s_test, facts.z_test), evidence);
    observe_result(ds::sample_mask(ctx(regs, 0x28c38), ctx(regs, 0x28c3c)), evidence);
    observe_result(ds::alpha_to_coverage(ctx(regs, 0x28b70)), evidence);

    let clip = ctx(regs, 0x28810);
    let range_free = t.depth.is_none_or(|d| matches!(d.format, vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT));
    let view = |n| ds::viewport(ctx(regs, 0x28818), ds::viewport_words(regs, n), range_free, ds::clip_negative_one(clip));
    let (low, high) = (ctx(regs, 0x282d0), ctx(regs, 0x282d4));
    let clamp = match view(0) {
        Ok(v) => {
            let depth = [v[4], v[5]];
            observe_result(ds::clip_volume(clip, ctx(regs, 0x2800c), low, high, depth), evidence);
            let clamp = ds::clamp_range(clip, low, high, depth);
            if !range_free && clamp.is_some_and(|r| r.into_iter().any(|w| !(0.0..=1.0).contains(&f32::from_bits(w)))) {
                evidence.failure(ds::refusal::CLAMP_RANGE);
            }
            Some(clamp)
        }
        Err(name) => {
            evidence.failure(name);
            evidence.unevaluated("clip_and_clamp:viewport_zero_depth");
            None
        }
    };
    if ds::vs_out_viewports(ctx(regs, 0x2881c)) {
        for n in 1..ds::VIEWPORTS as u32 {
            if ds::viewport_unprogrammed(ds::viewport_words(regs, n)) { continue; }
            match (view(n), clamp) {
                (Ok(v), Some(clamp)) => {
                    if !ds::viewport_clamp_matches(clip, ctx(regs, 0x282d0 + 8 * n), ctx(regs, 0x282d4 + 8 * n), [v[4], v[5]], clamp) {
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

    let logic = ds::logic_op((ctx(regs, 0x28808) >> 16) & 0xff);
    let mut rop_slots = (false, false);
    for (i, slot) in t.colors.iter().enumerate() {
        let Some(slot) = slot else { continue };
        let control = ctx(regs, 0x28780 + 4 * i as u32);
        let blend = control & (1 << 30) != 0;
        if blend && !super::super::targetstate::slot_bypasses_blend(ctx(regs, 0x28c70 + 0x3c * i as u32)) {
            if tables::blend_equation(control).is_err() { evidence.failure(refusal::BLEND_UNSUPPORTED); }
            match ds::observed_blend_offer(slot.format) {
                Some(false) => evidence.failure(ds::refusal::BLEND_FORMAT),
                Some(true) => {}
                None => evidence.unevaluated(format!("blend_format:color_slot_{i}:device_offer")),
            }
        }
        if matches!(logic, Ok(Some(_))) && sel.mask(i) != 0 {
            if control & (1 << 31) == 0 {
                rop_slots.0 = true;
                if blend { evidence.failure(ds::refusal::LOGIC_OP_BLEND); }
                if !ds::takes_logic_op(slot.format) { evidence.failure(ds::refusal::LOGIC_OP_FLOAT); }
            } else {
                rop_slots.1 = true;
            }
        }
    }
    if rop_slots.0 && rop_slots.1 { evidence.failure(ds::refusal::LOGIC_OP_SLOTS); }
    observe_result(logic, evidence);
}
