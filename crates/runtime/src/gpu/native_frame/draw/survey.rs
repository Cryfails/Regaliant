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
    fn survey_into(&mut self, _at: &At, c: &CommandCtx<'_>, cx: &mut Ctx<'_>, pair: Option<&StagePair>, prepare_err: Option<&'static str>, out: &mut Vec<Reason>) {
        let regs = c.regs;
        let replay = cx.unrun.is_replay();
        let direct = matches!(c.opcode, op::DRAW_INDEX_AUTO | op::DRAW_INDEX_OFFSET_2 | op::DRAW_INDEX_2);
        let indirect = matches!(c.opcode, op::DRAW_INDEX_INDIRECT | op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDIRECT);
        if !direct && !indirect {
            out.push(Reason::own(refusal::DRAW_OPCODE_UNSUPPORTED));
            return;
        }
        if c.predicated {
            out.push(Reason::own(refusal::DRAW_PREDICATED));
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
        let slot: Option<Option<u8>> = if indirect {
            match instance_slot_for(true, pair) {
                Ok(s) => Some(s),
                Err(n) => {
                    out.push(Reason::own(n));
                    None
                }
            }
        } else {
            Some(None)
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
        if let (true, Some(Issue::Indirect { indexed: rec_indexed, args, count, stride, index, .. })) = (replay, &issue) {
            if cx.unrun.covers(args.range) {
                out.push(Reason::with(refusal::INDIRECT_ARGS_UNRUN_WRITER, true, cx.unrun.roots_or_unknown(args.range)));
                out.push(Reason::unknown("indirect_args_words"));
            } else {
                let slotted = indirect_slot(pair, if let Some(Issue::Indirect { start_loc, .. }) = &issue { *start_loc } else { 0 }).ok();
                let (vertex_word, instance_word) = if *rec_indexed { (3, 4) } else { (2, 3) };
                let record = record_bytes(*rec_indexed) as usize;
                for i in 0..u64::from(*count) {
                    let at = GuestRange { base: args.range.base + i * u64::from(*stride), len: record as u64 };
                    let mut bytes = [0u8; 20];
                    match cx.io.arena.read(at, &mut bytes[..record]) {
                        Ok(()) => {
                            let word = |k: usize| u32::from_le_bytes([bytes[4 * k], bytes[4 * k + 1], bytes[4 * k + 2], bytes[4 * k + 3]]);
                            if word(vertex_word) != 0 {
                                out.push(Reason::own(refusal::INDIRECT_BASE_VERTEX));
                            }
                            match slotted {
                                Some(false) if word(instance_word) != 0 => out.push(Reason::own(refusal::INDIRECT_START_INSTANCE)),
                                None => out.push(Reason::unknown("start_instance_slot")),
                                _ => {}
                            }
                        }
                        // (Words a recorded command wrote are drawn with a named hole, not refused.)
                        Err(super::super::compute::refusal::DESC_BLOCK_GPU_WRITTEN) => {}
                        Err(e) => out.push(Reason::own(e)),
                    }
                }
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
        let state = decoded.as_ref().and_then(|(t, f)| match state_of(regs, t, f, sel, indexed) {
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
            if s.scissor.extent.width == 0 || s.scissor.extent.height == 0 {
                // Nothing of it is inside the scissor: it draws no pixel, and nothing below applies.
                return;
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
                if let Ok(items) = &p_items {
                    if let Err(n) = check_program(program, GfxStage::Pixel, items) {
                        out.push(Reason::own(n));
                    }
                    if items.iter().any(|i| matches!(i, Item::StorageImage { .. })) {
                        let early = targets::ctx(regs, 0x2880C) & (1 << 12) != 0;
                        if early != program.ps_early_tests {
                            out.push(Reason::own(refusal::PS_EARLY_TESTS_DIFFER));
                        }
                        if early && targets::ctx(regs, 0x2880C) & 7 != 0 {
                            out.push(Reason::own(refusal::PS_EARLY_TESTS_DEPTH_EXPORT));
                        }
                        let dctl = targets::ctx(regs, 0x28800);
                        let may_reject = dctl & 1 != 0 || dctl & (1 << 3) != 0 || (dctl & 2 != 0 && (dctl >> 4) & 7 != 7);
                        if !early && may_reject {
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
        for (io, items) in [(Some(&pair.vertex), &v_items), (pair.pixel.as_ref(), &p_items)] {
            let (Some(io), Ok(items)) = (io, items) else { continue };
            for item in items {
                match *item {
                    Item::Buffer { res, .. } => match io.buffer(res) {
                        Err(n) => out.push(Reason::own(n)),
                        Ok((r, ..)) if r.len == 0 => out.push(Reason::own(refusal::BUFFER_EMPTY)),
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
                            for t in entries {
                                for n in cx.images.survey_texture(&t, false, uses) {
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
                            if let Some(n) = cx.images.survey_sampler_compare(&s, matches!(*item, Item::CompareSampler { .. }), io.uses_of(res)) {
                                out.push(Reason::own(n));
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
                    let (findings, _) = unrun_findings(cx, pair, [v, p], issue.as_ref().unwrap_or(&dummy), true);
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
