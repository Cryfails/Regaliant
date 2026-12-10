//! The replay's report of every reason a refused dispatch fails for on its own (`holes-<i>.txt`, `also:`). Report only: it
//! reads what `SeamCompute::run` decides with, each check by itself and not behind the first refusal, and records and
//! changes nothing. A check that needs an input a failed one left unknown is not run: the input is named
//! `unknown:<input>`. Reasons that depend on a command that did not run (or ran on unproven data) are cascade ones (`*`).

use super::*;
use crate::gpu::native_frame::issue::seam::{Reason, Reasons};

impl SeamCompute {
    /// Every reason the dispatch fails for on its own; `why`: the refusal the walk named.
    pub(super) fn survey(&mut self, at: &At, d: &DispatchPacket, program: u64, regs: &Regs, cx: &mut Ctx<'_>, why: &Why) -> Reasons {
        let mut found: Vec<Reason> = Vec::new();
        self.survey_into(at, d, program, regs, cx, &mut found);
        self.lax.borrow_mut().clear();
        Reasons::of(&why.hole, found)
    }

    fn survey_into(&mut self, at: &At, d: &DispatchPacket, program: u64, regs: &Regs, cx: &mut Ctx<'_>, out: &mut Vec<Reason>) {
        let hole_of = |w: &Why| Reason::own(w.hole.clone());
        let replay = cx.unrun.is_replay();
        let run_all = cx.unrun.run_all();
        if d.predicated {
            out.push(Reason::own(refusal::PREDICATION_UNPROVEN));
        }
        let Some(cs) = NonZeroU64::new(program) else {
            out.push(Reason::own(refusal::PGM_EMPTY));
            out.push(Reason::unknown("store_program"));
            return;
        };
        let id = ComputeId { cs, spec: ComputeSpec { wave64: d.initiator & INITIATOR_W32 == 0 } };
        let user_sgprs = (regs.get(Space::Sh, REG_RSRC2) >> 1) & 0x1F;
        let code_base = program_address(regs);

        // The store's answer.
        let mut specs: Option<(Vec<Option<ResSpec>>, bool)> = None;
        // `--run-all`: the lax store's program stands in for a strict miss, as `run` takes it (its slots are used below).
        let mut lax_slots: Option<ComputeSlots> = None;
        let mut by_header: Option<DispatchHeader> = None;
        let prog = match cx.shaders.compute(&id) {
            Ok(p) => Some(p),
            // One id under several stored headers: the dispatch's own RSRC2 and thread counts choose, as `run` does.
            Err(refusal::STORE_HEADER_AMBIGUOUS) => match DispatchHeader::read(regs) {
                Ok(header) => match cx.shaders.compute_by_header(&id, &header) {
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
                },
                Err(n) => {
                    out.push(Reason::own(n));
                    None
                }
            },
            Err(refusal::STORE_SPEC_AMBIGUOUS) => match self.dispatch_specs(cx.io.arena, cx.unrun.book(), at, regs, program) {
                Ok((s, addresses)) => {
                    let r = cx.shaders.compute_for(&id, &s[..], addresses);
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
                    None
                }
            },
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
                if local != p.object.local_size || regs.get(Space::Sh, REG_RSRC2) != p.rsrc2 {
                    out.push(Reason::own(refusal::REGS_DIFFER_HEADER));
                }
            }
            None => out.push(Reason::unknown("store_program")),
        }
        if user_sgprs > MAX_USER_SGPRS {
            out.push(Reason::own(refusal::USER_SGPR_OVER_16));
        }

        // The launch.
        let start = if d.initiator & INITIATOR_FORCE_START_AT_000 != 0 { [0; 3] } else { [regs.get(Space::Sh, REG_START_X), regs.get(Space::Sh, REG_START_X + 1), regs.get(Space::Sh, REG_START_X + 2)] };
        match (d.groups, d.indirect) {
            (Some(g), None) => {
                if let Err(n) = direct_launch(g, start, d.initiator, local, self.gpu.max_group_count()) {
                    out.push(Reason::own(n));
                }
            }
            (None, Some(r)) => {
                if let Err(n) = cx.io.arena.locate(r) {
                    out.push(Reason::own(n));
                }
                if replay && cx.unrun.covers(r) {
                    out.push(Reason::with(refusal::INDIRECT_ARGS_UNRUN_WRITER, true, cx.unrun.roots_or_unknown(r)));
                    out.push(Reason::unknown("indirect_args_words"));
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
            return;
        }
        let analysed = match self.plan(cx.io.arena, program, code_base, regs.get(Space::Sh, REG_RSRC2), super::tid_seeds(regs)) {
            Ok(a) => a,
            Err(w) => {
                out.push(hole_of(&w));
                out.push(Reason::unknown("plan"));
                return;
            }
        };
        let plan = &analysed.plan;
        if at.queue == crate::gpu::GFX && analysed.order == WaveOrder::Refused {
            out.push(Reason::own(refusal::GFX_DISPATCH_ORDER_UNPROVEN));
        } else if analysed.order == WaveOrder::Refused && d.initiator & INITIATOR_ORDERED_APPEND != 0 {
            out.push(Reason::own(refusal::ORDERED_APPEND_WITH_ORDERED_COUNT));
        }
        let Some(prog) = prog else {
            out.push(Reason::unknown("store_slots"));
            self.survey_resources(at, regs, cx, plan, &analysed.image_uses, &analysed.fetches, None, user_sgprs, code_base, false, d.initiator & super::INITIATOR_W32 == 0, out);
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
        if !same {
            out.push(Reason::own(refusal::PLAN_DIFFERS_STORE));
        }
        let slots = match (&lax_slots, &specs) {
            (Some(l), _) => Ok(l.clone()),
            (None, Some((s, addresses))) => self.slots.slots_for(&id, &s[..], *addresses),
            (None, None) => match &by_header {
                Some(h) => self.slots.slots_by_header(&id, h),
                None => self.slots.slots(&id),
            },
        };
        let slots = match slots {
            Ok(s) => Some(s),
            Err(n) => {
                out.push(Reason::own(n));
                None
            }
        };
        if tr::sgpr_data_dwords(plan) > SGPR_BLOCK_MAX {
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
        self.survey_resources(at, regs, cx, plan, &analysed.image_uses, &analysed.fetches, slots.as_ref(), user_sgprs, code_base, prog.object.addresses, d.initiator & super::INITIATOR_W32 == 0, out);
    }

    /// The descriptors the program names and what each resolves to: words read as the walk reads them (the words a skipped
    /// command may have written, or the save does not prove, are the reasons), the V# and T# against the store's spec, the
    /// buffer's place, the image's and sampler's decode, and what the dispatch reads that nothing that ran proved.
    #[allow(clippy::too_many_arguments)]
    fn survey_resources(
        &mut self, at: &At, regs: &Regs, cx: &mut Ctx<'_>, plan: &Plan, image_uses: &[crate::gpu::native_frame::issue::seam::ImageUses], fetches: &[Vec<crate::gpu::native_frame::images::Fetch>], slots: Option<&ComputeSlots>,
        user_sgprs: u32, code_base: u64, addressed: bool, wave64: bool, out: &mut Vec<Reason>,
    ) {
        let replay = cx.unrun.is_replay();
        let run_all = cx.unrun.run_all();
        let user: Vec<u32> = (0..user_sgprs).map(|i| regs.get(Space::Sh, REG_USER_DATA + i)).collect();
        let guest = Guest { arena: cx.io.arena, stale: &self.stale, unrun: cx.unrun.book(), blanket: true, log: None, sub: cx.io.arena.submission(at.queue, at.submit), lax: None };
        // Scalar loads: the words the SGPR block holds.
        for (l, _) in plan.loads.iter().zip(tr::load_offsets(plan)) {
            match guest.ptr_addr(&l.ptr, &user, code_base) {
                Ok(base) => {
                    for k in 0..l.dwords as u64 {
                        if let Err(w) = guest.word(base + l.offset as u64 + 4 * k) {
                            out.push(word_reason(&w, cx));
                            break;
                        }
                    }
                }
                Err(w) => out.push(word_reason(&w, cx)),
            }
        }
        let recorded = super::super::ranges::RecordedBindings::new(plan, &guest, &user, code_base);
        let mut backings = super::super::ranges::TableBackings::new(plan);
        let tables = plan.resources.iter().enumerate().filter(|(_, res)| res.kind == ResKind::ImageTable).map(|(i, _)| {
            let source = super::prove_table_source(&guest, plan, i, &recorded, &user, code_base);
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
            let mut w = [0u32; 8];
            let mut readable = true;
            let table_bytes = match backings.bytes(i) {
                Ok(bytes) => bytes,
                Err(name) => {
                    out.push(Reason::own(name));
                    continue;
                }
            };
            for (k, p) in res.dwords.iter().take(8).enumerate().filter(|_| res.kind != ResKind::ImageTable && table_bytes != Some(Some(0))) {
                match guest.prov(p, &user, code_base) {
                    Ok(v) => w[k] = v,
                    Err(e) => {
                        out.push(word_reason(&e, cx));
                        readable = false;
                        break;
                    }
                }
            }
            if !readable {
                any_unread = true;
                continue;
            }
            match res.kind {
                ResKind::Buffer | ResKind::Global => {
                    let (base, size) = if res.kind == ResKind::Buffer {
                        let v = Vsharp::decode(&w);
                        if let Some(slot) = slot {
                            if buffer_spec(res.formatted, &v) != slot.spec {
                                out.push(Reason::own(refusal::SPEC_DIFFERS));
                            }
                        }
                        match super::buffer_range(&v, res, addressed, wave64) {
                            Ok(size) => (if res.scalar { v.base & !3 } else { v.base }, size),
                            Err(name) => {
                                out.push(Reason::own(name));
                                continue;
                            }
                        }
                    } else {
                        // The pointer as `Guest::ptr_addr` takes it: bits 47:0 of a canonical one, the named refusal for other high bits.
                        match crate::gpu::native_frame::guest::pointer_address(w[0] as u64 | (w[1] as u64) << 32) {
                            Ok(pointer) => (if res.scalar { pointer & !3 } else { pointer },
                                table_bytes.unwrap_or_else(|| super::global_extent(res))),
                            Err(_) => {
                                out.push(Reason::own(refusal::POINTER_HIGH_BITS));
                                continue;
                            }
                        }
                    };
                    let len = match super::super::ranges::require_bytes(size, res.kind) {
                        Ok(len) => len,
                        Err(name) => {
                            out.push(Reason::own(name));
                            continue;
                        }
                    };
                    match self.place(cx.io.arena, super::GuestRange { base, len }, !addressed) {
                        Err(e) => out.push(hole_name(&e)),
                        Ok(placed) => {
                            if replay && res.read && placed.range.len > 0 && cx.unrun.covers(placed.range) {
                                out.push(Reason::with(refusal::UNRUN_WRITER_READ, true, cx.unrun.roots_or_unknown(placed.range)));
                            }
                            // A read over an image's memory is served by a sync of the image's guest bytes into the arena
                            // (`ImageStore::sync_to_arena`): the reason is what that would refuse by, and the save's GPU-image holes it serves
                            // are no reason.
                            let owed = res.read && placed.range.len > 0 && cx.images.guest_sync_owed(cx.io.arena, placed.range);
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
                    survey_image(cx, &w, res.written, res.read, uses, slot.map(|s| s.spec), out);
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
                    if let Some(n) = cx.images.survey_sampler(&[w[0], w[1], w[2], w[3]], Default::default()) {
                        out.push(Reason::own(n));
                    }
                }
                ResKind::ImageTable => {
                    // The entries as the dispatch reads them: T#s from the table's base, each against the store's spec.
                    match tables.next().expect("one result per table resource") {
                        Err(e) => out.push(word_reason(&e, cx)),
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
                                            out.push(word_reason(&e, cx));
                                            readable = false;
                                            break;
                                        }
                                    }
                                }
                                if readable {
                                    // The run binds an entry that is not the stored program's kind of view as the null slot and names it only
                                    // if a lane selects it (`run`: `spec_fits`), so such an entry is no reason of the command; one that fits is
                                    // checked by every rule but the spec (which `table_entry_fits` is).
                                    if table_entry_fits(slot.map(|s| s.spec), &tw) {
                                        survey_image(cx, &tw, false, true, uses, None, out);
                                    }
                                } else {
                                    any_unread = true;
                                    break;
                                }
                            }
                        }
                        Ok(_) => {}
                    }
                }
            }
        }
        if any_unread {
            out.push(Reason::unknown("descriptor_words"));
        }
        if replay && cx.unrun.unknown() > 0 && !unknown_writers_done {
            unknown_writers_done = true;
            out.push(Reason::with(refusal::UNRUN_WRITER_READ, true, cx.unrun.unknown_roots()));
        }
        let _ = unknown_writers_done;
    }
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
fn word_reason(w: &Why, cx: &Ctx<'_>) -> Reason {
    if w.verdict == refusal::UNRUN_WRITER_READ {
        let roots = w.addr.map(|a| cx.unrun.roots_or_unknown(GuestRange { base: a, len: 4 })).unwrap_or_default();
        return Reason::with(refusal::UNRUN_WRITER_READ, true, roots);
    }
    Reason::own(w.hole.clone())
}

fn hole_name(w: &Why) -> Reason {
    Reason::own(w.hole.clone())
}

/// The reasons one image bound by a dispatch (a T# of a descriptor or a table entry) fails for on its own: its spec against the
/// store's, what the image store refuses it by, and the contents it reads that nothing that ran proved.
fn survey_image(cx: &Ctx<'_>, w: &[u32; 8], written: bool, read: bool, uses: crate::gpu::native_frame::issue::seam::ImageUses, spec: Option<ResSpec>, out: &mut Vec<Reason>) {
    let replay = cx.unrun.is_replay();
    let run_all = cx.unrun.run_all();
    let t = Tsharp::decode(w);
    match image_spec(&t) {
        Err(n) => out.push(Reason::own(n)),
        Ok(want) => {
            if let Some(spec) = spec {
                if want != spec {
                    out.push(Reason::own(refusal::SPEC_DIFFERS));
                }
            }
        }
    }
    for n in cx.images.survey_texture(w, written, uses) {
        out.push(Reason::own(n));
    }
    if replay {
        let bytes = crate::gpu::native_frame::images::texture_bytes(w).ok();
        if bytes.is_some_and(|r| cx.unrun.covers_memory(r)) {
            out.push(Reason::with(hole::READ_BEFORE_WRITE, true, crate::gpu::native_frame::draw::image_roots(cx, t.base, bytes)));
        }
        let (lo, hi) = if written { (t.base_level, t.base_level) } else { uses.reach.levels(t.base_level, t.last_level, t.min_lod) };
        if read {
            if let Some((name, _, refused)) = cx.images.unproven_contents_why(t.base, lo, hi, crate::gpu::native_frame::images::texture_layers(w)) {
                out.push(Reason::with(name, refused, if refused { crate::gpu::native_frame::draw::image_roots(cx, t.base, bytes) } else { Vec::new() }));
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
        [0, 0, 0, ty << 28, 0, 0, 0, 0]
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
