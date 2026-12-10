use super::*;
use crate::gpu::cp::Space::{self, Sh};
use crate::gpu::exec::{Exec, rres::{PlaceConfig, Placement, PlacementKind, PlacementWalk}, settled::{Span, SpanPacket}};
use crate::gpu::native_pass::direct::{
    bindings::{Descriptor, Descriptors, INFO_DWORDS, ResolvedView},
    walk::{IndexBinding, PartRecorder, PreparedRun, RunBudget},
};
use crate::gpu::native_pass::rres_settle::RresSettle;
use ash::vk;

#[derive(Clone, Copy)]
pub(super) struct FrozenDraw {
    pub(super) ordinal: usize,
    pub(super) at: u64,
    pub(super) words: DrawWords,
    pub(super) location: u32,
}

#[derive(Default)]
pub(super) struct Scratch {
    pub(super) draws: Vec<FrozenDraw>,
    members: Vec<u64>,
    packets: Vec<SpanPacket>,
    pub(super) plan: Option<P3Plan>,
    handles: Vec<u16>,
    recorder: Option<PartRecorder>,
    resolved_runs: Vec<(EmitState, PreparedRun)>,
    placement: Option<PlacementWalk>,
    answers: Vec<Placement>,
    reads: Vec<(u64, u64)>,
    sampled: Vec<vk::Image>,
    stencil: Vec<vk::Image>,
    prices: Vec<RunBudget>,
    room: DrawRoom,
    sgpr: Vec<u32>,
}

impl Scratch {
    pub(super) fn clear(&mut self) {
        self.draws.clear();
        self.members.clear();
        self.packets.clear();
        if let Some(plan) = &mut self.plan {
            plan.inputs.clear();
            plan.words.clear();
        }
        self.handles.clear();
        if let Some(recorder) = &mut self.recorder { recorder.start(Default::default()); }
        self.resolved_runs.clear();
        self.placement = None;
        self.answers.clear();
        self.reads.clear();
        self.sampled.clear();
        self.stencil.clear();
        self.prices.clear();
        self.room.runs.clear();
        self.sgpr.clear();
    }

    pub(super) fn freeze(
        &mut self, part: &Part<'_>, record: &SealRecord, globals: &ShGlobals,
        actions: &mut Vec<ShAction>, starts: &mut Vec<u32>,
    ) -> Result<(), Refusal> {
        self.clear();
        actions.clear();
        starts.clear();
        let packets = record.packets.as_ref().filter(|p| p.generation == generation(part.walk))
            .ok_or(Refusal::DrawLocationUnread)?;
        let src = self.plan.as_ref().map_or(Source::LIVE, |plan| plan.src);
        let mut prior = None;
        let mut run_facts = None;
        for ordinal in part.ordinals.clone() {
            let (member, run, words) = part.member(ordinal).ok_or(Refusal::MemberUnsettled)?;
            let at = member.draw;
            if at < part.walk.bounds.cursor || at.checked_add(20).is_none_or(|end| end > part.walk.span_end)
                || prior.is_some_and(|last| at <= last)
            { return Err(Refusal::ProgramInterface); }
            let packet = packets.ordinal(at).ok_or(Refusal::DrawLocationUnread)?;
            let (offset, location) = draw_source(packets, packet, at)?;
            if offset != member.offset { return Err(Refusal::SpanStateDiffers); }
            let base = sealed(member.base)?;
            let rec_addr = base.checked_add(u64::from(offset)).filter(|&a| crate::gpu::cp::valid(a, 20))
                .ok_or(Refusal::MemberUnsettled)?;
            let index = sealed(run.index)?;
            index_range(index, words)?;
            let instance = sealed(run.instance)?;
            let run_id = u32::try_from(part.view.run_ordinal(member)).map_err(|_| Refusal::ProgramInterface)?;
            if run_facts.as_ref().is_none_or(|(id, _)| *id != run_id) {
                if run_id >= record.need.runs || run_facts.is_some_and(|(id, _)| id >= run_id) {
                    return Err(Refusal::ProgramInterface);
                }
                let pair = segment_of(&record.need.segments, run_id).ok_or(Refusal::StoreMiss)?.pair;
                let lowered = (src.lowered)(pair.handle).ok_or(Refusal::StoreMiss)??;
                if (src.cpu_args)() != Some(false) { return Err(Refusal::CpuArgsUnproven); }
                run_facts = Some((run_id, lowered.vertex.user_mask));
            }
            let (_, user_mask) = run_facts.ok_or(Refusal::ProgramInterface)?;
            let uses_base_word = selected_use(user_mask, location, instance)?;
            let sh = ShMember { record: words.0, rec_addr, index, inst_loc: instance };
            let facts = ProgramFacts { cpu_args: None, uses_base_word };
            let action = part::sh_decide_at(globals, facts, &sh, location).map_err(|reason| match reason {
                ShStop::Unknown => Refusal::ShActionUnknown,
                ShStop::IndexBounds => Refusal::IndexBounds,
            })?;
            self.draws.push(FrozenDraw { ordinal, at, words, location });
            self.members.push(at);
            actions.push(action);
            starts.push(words.0[4]);
            prior = Some(at);
        }
        let first = *self.members.first().ok_or(Refusal::ProgramInterface)?;
        let last = *self.members.last().ok_or(Refusal::ProgramInterface)?;
        let first = packets.ordinal(first).ok_or(Refusal::DrawLocationUnread)?;
        let last = packets.ordinal(last).ok_or(Refusal::DrawLocationUnread)?;
        for ordinal in first..=last {
            let (at, words) = packets.packet(ordinal).ok_or(Refusal::SpanStateUnread)?;
            self.packets.push(SpanPacket { at, header: words[0],
                first: words.get(1).copied().unwrap_or(0), second: words.get(2).copied().unwrap_or(0) });
        }
        Ok(())
    }

    pub(super) fn open_words(
        &mut self, seal: &SealNeed, runs: &[SealedRun], sh: &[ShAction], starts: &[u32],
        witness: &mut dyn FnMut(usize, Space, u32, u32) -> bool, exec: Option<&Exec>,
    ) -> Result<(), Refusal> {
        let first = self.draws.first().ok_or(Refusal::ProgramInterface)?.ordinal;
        if self.draws.len() != starts.len() || runs.first().is_none_or(|run| run.first != first)
            || runs.windows(2).any(|pair| pair[0].first >= pair[1].first)
        { return Err(Refusal::ProgramInterface); }
        let plan = self.plan.get_or_insert_with(|| P3Plan::from_parts(first, self.draws.len(), seal,
            Need { words: 0, sgpr_dwords: 0 }, Vec::new(), Source::LIVE));
        let src = plan.src;
        for (index, run) in runs.iter().enumerate() {
            let at = run.run.filter(|&at| at < seal.runs).ok_or(Refusal::ProgramInterface)?;
            let relative = run.first.checked_sub(first).filter(|&i| i < self.draws.len()).ok_or(Refusal::ProgramInterface)?;
            let pair = segment_of(&seal.segments, at).ok_or(Refusal::StoreMiss)?.pair;
            let lowered = (src.lowered)(pair.handle).ok_or(Refusal::StoreMiss)??;
            if lowered.writes_resource || !lowered.writes.is_some_and(|writes|
                writes.draw_no_address_stores() && writes.write_bits == [0; lowering::WRITE_STAGES])
            { return Err(Refusal::StageWrites); }
            let root = run.root.map_err(|_| Refusal::BindUnknown)?;
            let root = run.root_words()?.map(|words| lowering::RootRecord { words, guards: root.guards.map(root_guard) });
            let vs = run.header(0)?.ok_or(Refusal::ProgramInterface)?;
            if vs.instance != Some(sealed(run.instance)?) { return Err(Refusal::ProgramInterface); }
            let ps = run.header(1)?;
            let mut check = |space, key, value| witness(index, space, key, value);
            check_program((src.program)(vs, pair.vs), vs, &lowered.vertex, None, &mut check)?;
            match (ps, pair.ps, lowered.pixel.as_ref()) {
                (Some(header), Some(receipt), Some((stage, control))) if *control == pair.ps_word => {
                    check_program((src.program)(header, receipt), header, stage, Some(pair.ps_word), &mut check)?;
                }
                (None, None, None) => {
                    if !check(Sh, 0x08, 0) || !check(Sh, 0x09, 0) { return Err(Refusal::ForeignShader); }
                }
                _ => return Err(Refusal::ProgramInterface),
            }
            plan.inputs.push(RunInput { first: relative, lowered, root, stages: run.stages.map(lowering::StageHeader::from) });
            self.handles.push(pair.handle);
        }

        let span = if self.draws.len() == 1 { Span::Point }
            else { Span::Packets { packets: &self.packets, members: &self.members } };
        let kind = if self.draws.len() == 1 { SpanKind::Point } else { SpanKind::Packets };
        let exec = exec.ok_or(Refusal::BindUnknown)?;
        let mut settle = RresSettle::with_span(exec.settle_source(), span);
        store_client::evaluate_part_ordered(&mut plan.words, &plan.inputs, sh, starts, kind, witness, &mut settle)
    }

    pub(super) fn rendering_inputs(&self, targets: &targets::Targets) -> Result<(), &'static str> {
        use targets::{TargetFact, TargetKind};
        if !targets.complete() { return Err("streamout_unproven"); }
        if !matches!(targets.fact(TargetKind::Color), Some(TargetFact::None)) { return Err("colour_target_unread"); }
        if !matches!(targets.fact(TargetKind::Depth), Some(TargetFact::Ranges(_))) { return Err("target_record_unread"); }
        for (_, written) in targets.intervals() {
            for &(start, bytes) in &self.reads {
                let end = start.checked_add(bytes).ok_or("hazard_order_unproven")?;
                if start < written.end && written.start < end && start < end {
                    return Err("hazard_order_unproven");
                }
            }
        }
        // The attachment owner is configured state. The depth family still
        // needs the effective view and its backing lifetime at the DRAW.
        Err("effective_attachments_unread")
    }

    pub(super) fn vulkan(
        &mut self, runs: &[SealedRun], states: &[Result<PendingState, Refusal>], exec: &Exec,
    ) -> Result<(), Refusal> {
        // Per-draw resolves of a whole pass belong to its close (F1).
        spot::gate("Scratch::vulkan");
        let ctx = crate::gpu::vk::try_ctx().ok_or(Refusal::ProgramInterface)?;
        let device = ctx.direct.as_ref().ok_or(Refusal::ProgramInterface)?;
        let store = device.store.as_ref().ok_or(Refusal::StoreMiss)?;
        let plan = self.plan.as_ref().ok_or(Refusal::ProgramInterface)?;
        if runs.len() != states.len() || runs.len() != plan.inputs.len() { return Err(Refusal::ProgramInterface); }
        let walk = exec.begin_place_try(PlaceConfig::read()).map_err(|_| Refusal::BindUnknown)?;
        // How many descriptors a push layout holds: the rule the stores take (`setpool::push_choice`), asked once per part. 0 where the
        // device does not offer push descriptors: its programs have set layouts, which a C2W pair does not use (refused below).
        let push_limit = crate::gpu::native_frame::setpool::push_capacity() as usize;
        let ubo_align = ring::ubo_align(ctx.limits.min_uniform_buffer_offset_alignment, ctx.limits.min_storage_buffer_offset_alignment) as u32;
        self.reads.extend(plan.words.reads.ranges().map(|(at, bytes)| (at, bytes.len() as u64)));
        for (run_id, (run, state)) in runs.iter().zip(states).enumerate() {
            let Ok(PendingState::Checked(state)) = state else { return Err(Refusal::ProgramInterface); };
            let handle = self.handles[run_id];
            let objects = store_client::objects(handle).ok_or(Refusal::StoreMiss)?;
            let input = &plan.inputs[run_id];
            let (spec, pixel_spec, layout) = store.binding_layout(handle).ok_or(Refusal::StoreMiss)?;
            let range = objects.interface().push_ranges.first().copied().unwrap_or_default();
            // The pair has one pipeline layout: its stages share an interface. A push pair has the two-word push
            // constant range; a uniform pair has none (its descriptors carry the block offsets).
            let uniform = input.lowered.vertex.iface.is_uniform();
            if input.lowered.pixel.as_ref().is_some_and(|(pixel, _)| pixel.iface.is_uniform() != uniform) {
                return Err(Refusal::ProgramInterface);
            }
            if uniform {
                if !objects.interface().push_ranges.is_empty() { return Err(Refusal::ProgramInterface); }
            } else if range.offset != 0 || range.size != 8 || ctx.limits.max_push_constants_size < 8
                || range.stage_flags != (vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
            { return Err(Refusal::ProgramInterface); }
            if !objects.push || push_limit == 0 || objects.sgpr_pc == uniform || objects.set_layout == vk::DescriptorSetLayout::null()
                || objects.pipeline_layout == vk::PipelineLayout::null() || objects.shaders.geometry != vk::ShaderEXT::null()
                || (objects.shaders.fragment != vk::ShaderEXT::null()) != input.lowered.pixel.is_some()
            { return Err(Refusal::ProgramInterface); }
            state.state.validate(device.capabilities, objects.shaders).map_err(|_| Refusal::ProgramInterface)?;
            let (base, count, bits) = sealed(run.index)?;
            // The sealed width is in bits; the size and alignment are in bytes (never `bits` as bytes, never a default).
            let (bytes, format) = index_width_bits(bits)?;
            let size = u64::from(count) * bytes;
            let answer = exec.place_try(&walk, PlacementKind::Index, base, size).map_err(|_| Refusal::BindUnknown)?;
            let (buffer, offset, range) = answer.binding;
            if buffer == vk::Buffer::null() || offset % bytes != 0 || range < size {
                return Err(Refusal::IndexBounds);
            }
            self.answers.push(answer);
            self.reads.push((base, size));
            let index = IndexBinding { buffer, offset, format };
            let mut descriptors = Descriptors::new();
            let mut bases = [0; 2];
            for (i, stage) in [Some(&input.lowered.vertex), input.lowered.pixel.as_ref().map(|(stage, _)| stage)].into_iter().enumerate() {
                let Some(stage) = stage else { continue; };
                let spec = if i == 0 { spec } else { pixel_spec.ok_or(Refusal::ProgramInterface)? };
                if matches!(stage.iface, lowering::SgprIface::Push { pc } if usize::from(pc) != i * 4)
                    || usize::from(stage.descriptors) != 1 + stage.resources.len()
                {
                    return Err(Refusal::ProgramInterface);
                }
                let stages = if i == 0 { vk::ShaderStageFlags::VERTEX } else { vk::ShaderStageFlags::FRAGMENT };
                let put = |descriptors: &mut Descriptors, descriptor: Descriptor| {
                    let kind = match descriptor {
                        Descriptor::Sgpr(_, block) if block.uniform => vk::DescriptorType::UNIFORM_BUFFER,
                        Descriptor::Sgpr(..) | Descriptor::Buffer(..) => vk::DescriptorType::STORAGE_BUFFER,
                        Descriptor::Image(..) => vk::DescriptorType::SAMPLED_IMAGE,
                        Descriptor::Sampler(..) => vk::DescriptorType::SAMPLER,
                    };
                    if !layout.iter().any(|b| b.slot == descriptor.binding() && b.kind == kind.as_raw() as u32
                        && b.count == 1 && b.stages == stages.as_raw())
                    { return Err(Refusal::ProgramInterface); }
                    descriptors.push(descriptor, push_limit).map_err(|_| Refusal::ProgramInterface)
                };
                let words = plan.words.sgpr(run_id, i == 1).ok_or(Refusal::ProgramInterface)?;
                let (base, stage_words) = pack_stage(&mut self.sgpr, stage, words, ubo_align)?;
                put(&mut descriptors, stage.sgpr_descriptor(base))?;
                bases[i] = base;
                for (descriptor, resource) in stage.resources.iter().enumerate() {
                    let (id, raw) = plan.words.descriptor(run_id, i == 1, descriptor).ok_or(Refusal::ProgramInterface)?;
                    if id != resource.resource || resource.written || raw.len() != resource.descriptor.len() {
                        return Err(Refusal::ProgramInterface);
                    }
                    let kind = spec.resources.get(usize::from(id)).ok_or(Refusal::ProgramInterface)?;
                    let (binding, info) = resolve(exec, &walk, resource, kind, raw, &mut self.answers,
                        &mut self.reads, &mut self.sampled, &mut self.stencil)?;
                    put(&mut descriptors, binding)?;
                    let at = usize::from(resource.info_dst);
                    stage_words.get_mut(at..at + INFO_DWORDS).ok_or(Refusal::ProgramInterface)?.copy_from_slice(&info);
                }
                for word in stage.words.iter() {
                    if let lowering::Src::Info { resource, .. } = word.src
                        && !stage.resources.iter().any(|binding| binding.resource == resource)
                    { return Err(Refusal::ProgramInterface); }
                }
            }
            if descriptors.items().len() != layout.len() { return Err(Refusal::ProgramInterface); }
            self.resolved_runs.push((state.state.clone(),
                PreparedRun::new(objects.shaders, objects.pipeline_layout, descriptors, bases, !uniform, index)));
        }
        // One upload after every present stage has its resolved Info words. The slot
        // keeps the occupied range even if the rest of preparation refuses.
        let uploaded = exec.stage_c2w_sgpr(&self.sgpr)?;
        let recorder = self.recorder.get_or_insert_with(|| PartRecorder::new(device.capabilities));
        recorder.start(uploaded);
        for (state, run) in self.resolved_runs.drain(..) {
            recorder.push(state, run);
        }
        recorder.budget(&mut self.prices);
        let end = self.draws.last().ok_or(Refusal::MemberUnsettled)?.ordinal.checked_add(1)
            .ok_or(Refusal::PartExtended)?;
        self.room.price(runs.iter().map(|run| run.first), end, &self.prices)?;
        self.placement = Some(walk);
        Ok(())
    }
}

/// Identity of a retained target view, from the target and pass proof owners.
#[derive(Clone, Debug, Eq, PartialEq)]
struct Attachment {
    image: vk::Image,
    view: vk::ImageView,
    backing_generation: u64,
    format: vk::Format,
    swizzle: u32,
    aspects: vk::ImageAspectFlags,
    mips: Range<u32>,
    slices: Range<u32>,
    layout: vk::ImageLayout,
    load: vk::AttachmentLoadOp,
    store: vk::AttachmentStoreOp,
    clear: [u32; 2],
}

impl Attachment {
    fn info(&self) -> vk::RenderingAttachmentInfo<'static> {
        let clear = vk::ClearDepthStencilValue { depth: f32::from_bits(self.clear[0]), stencil: self.clear[1] };
        vk::RenderingAttachmentInfo::default()
            .image_view(self.view).image_layout(self.layout).load_op(self.load).store_op(self.store)
            .clear_value(vk::ClearValue { depth_stencil: clear })
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct RenderingIdentity {
    bind_serial: u64,
    range_record: Vec<(u8, Range<u64>)>,
    depth: Attachment,
    stencil: Option<Attachment>,
    area: vk::Rect2D,
    layers: u32,
    samples: vk::SampleCountFlags,
    flags: vk::RenderingFlags,
    view_mask: u32,
    hazard_serial: u64,
    effect_serial: u64,
}

struct Transition {
    /// Ordered commands backed by the proved completion prefix.
    outside: Vec<defer::NativeRenderOp>,
    inside: Vec<defer::NativeRenderOp>,
    order_proven: bool,
    pending_alias: bool,
    clear_substitution: bool,
    resolve_absent: bool,
    load_clear_applied: bool,
}

impl RenderingIdentity {
    /// A complete pass proof is required to build this plan. The plan can be
    /// held or dropped without changing the live scope or applying a clear.
    #[allow(dead_code)] // The armed route refuses while the effective view record is unread.
    fn plan(&self, open: Option<&Self>, transition: Transition, recorder: &PartRecorder)
        -> Result<defer::NativeRenderingCommands, Refusal>
    {
        use defer::NativeRenderOp as Op;
        if transition.clear_substitution { return Err(Refusal::ClearSubstitution); }
        if transition.pending_alias { return Err(Refusal::ClearPending); }
        if !transition.order_proven || !transition.resolve_absent { return Err(Refusal::RenderingUnavailable); }
        if !recorder.check_samples(self.samples) { return Err(Refusal::SampleCountDiffers); }
        if !self.depth.aspects.contains(vk::ImageAspectFlags::DEPTH)
            || self.stencil.as_ref().is_some_and(|stencil| !stencil.aspects.contains(vk::ImageAspectFlags::STENCIL))
        { return Err(Refusal::Target); }
        let reuse = open == Some(self) && transition.outside.is_empty();
        let mut commands = Vec::new();
        if !reuse {
            let load_clear = std::iter::once(&self.depth).chain(self.stencil.as_ref())
                .any(|attachment| attachment.load == vk::AttachmentLoadOp::CLEAR);
            // A cold restart requires an independently proved resume record
            // with LOAD if a previous begin already applied this clear.
            if load_clear && transition.load_clear_applied { return Err(Refusal::ClearPending); }
            if open.is_some() { commands.push(Op::End); }
            commands.extend(transition.outside);
            commands.push(Op::Begin(defer::NativeBegin {
                flags: self.flags, area: self.area, layers: self.layers, view_mask: self.view_mask,
                depth: self.depth.info(), stencil: self.stencil.as_ref().map(Attachment::info),
            }));
        } else if !transition.load_clear_applied
            && std::iter::once(&self.depth).chain(self.stencil.as_ref()).any(|a| a.load == vk::AttachmentLoadOp::CLEAR)
        {
            return Err(Refusal::ClearPending);
        }
        commands.extend(transition.inside);
        defer::NativeRenderingCommands::new(open.is_some(), commands).ok_or(Refusal::RenderingUnavailable)
    }
}

const DRAW: defer::NativeBudget = defer::NativeBudget { ops: 1, words: 0 };

struct DrawCost {
    members: Range<usize>,
    opener: RunBudget,
    after: defer::NativeBudget,
}

#[derive(Default)]
struct DrawRoom {
    runs: Vec<DrawCost>,
}

impl DrawRoom {
    fn price(&mut self, starts: impl DoubleEndedIterator<Item = usize> + ExactSizeIterator, end: usize,
        prices: &[RunBudget],
    ) -> Result<(), Refusal> {
        self.runs.clear();
        if starts.len() != prices.len() { return Err(Refusal::ProgramInterface); }
        let mut next = end;
        let mut after = defer::NativeBudget::default();
        for (start, &opener) in starts.zip(prices).rev() {
            if start >= next { return Err(Refusal::ProgramInterface); }
            self.runs.push(DrawCost { members: start..next, opener, after });
            after = add(add(after, opener.changed)?, defer::NativeBudget { ops: next - start, words: 0 })?;
            next = start;
        }
        self.runs.reverse();
        Ok(())
    }

    /// The caller supplies the currently bound ordinal, if it has not retired the prefix.
    /// With a cold cut the new first member pays the full opener for its actual run.
    fn at(&self, ordinal: usize, bound: Option<usize>) -> Result<(defer::NativeBudget, defer::NativeBudget), Refusal> {
        let run = self.runs.partition_point(|run| run.members.end <= ordinal);
        let current = self.runs.get(run).filter(|cost| cost.members.contains(&ordinal)).ok_or(Refusal::PartMoved)?;
        let opener = match bound {
            Some(last) if last == run => defer::NativeBudget::default(),
            Some(last) if last.checked_add(1) == Some(run) => current.opener.changed,
            _ => current.opener.cold,
        };
        let member = add(opener, DRAW)?;
        let suffix = add(add(current.after, opener)?, defer::NativeBudget { ops: current.members.end - ordinal, words: 0 })?;
        Ok((member, suffix))
    }
}

impl DrawRoom {
    /// Plan the exact first/cold suffix with the rendering transition included.
    /// The hold consumer in .41 rechecks the same transition and list before CAS.
    #[allow(dead_code)]
    fn reserve(&self, cb: u64, first: usize, rendering: &defer::NativeRenderingCommands)
        -> Result<defer::NativeReservation, Refusal>
    {
        let (_, suffix) = self.at(first, None)?;
        defer::NativeReservation::reserve(cb, add(rendering.budget(), suffix)?).map_err(room_error)
    }

    #[allow(dead_code)]
    fn hold<'a>(&self, room: &defer::NativeReservation, ordinal: usize, bound: Option<usize>,
        rendering: &'a defer::NativeRenderingCommands,
    ) -> Result<defer::HeldNativeRendering<'a>, Refusal> {
        let (member, suffix) = self.at(ordinal, bound)?;
        room.hold(rendering, member, add(rendering.budget(), suffix)?).map_err(room_error)
    }
}

fn room_error(error: defer::RoomError) -> Refusal {
    match error {
        defer::RoomError::Unheld => Refusal::Unheld,
        defer::RoomError::Short => Refusal::DeferRoomShort,
    }
}

fn add(a: defer::NativeBudget, b: defer::NativeBudget) -> Result<defer::NativeBudget, Refusal> {
    a.add(b).ok_or(Refusal::DeferRoomShort)
}

#[allow(dead_code)] // Whole-pass dispatch and the R-RES adapter land at integration.
pub(in crate::gpu::native_pass) mod spot {
    use super::{area, defer, loadop, Range, Refusal, vk};
    use crate::gpu::{images::ImageKey, native_pass::requested_at_boot};
    use ash::vk::Handle;
    use defer::{NativeBudget, NativeRenderOp as Op, NativeRenderingCommands};
    use std::{cell::Cell, marker::PhantomData};

    const ATTACHMENTS: &str = "effective_attachments_unread";
    const CLEAR_ORDER: &str = "reaching_ordered_clear_events";
    const ORDER: &str = "rendering_boundary_and_load_store_order";
    const CONTENTS: &str = "depth_contents_unproved";
    const HTILE: &str = "htile_state_unproved";
    const QUEUE: &str = "consumer_queue_unordered";
    const PARTIAL: &str = "setup_clear_partial";
    const FADE_RETURN: u64 = 0xa130c1;
    const QUEUE_GRAPHICS: u32 = 0;
    const DEPTH: vk::ImageAspectFlags = vk::ImageAspectFlags::DEPTH;

    /// A packet kind seen between the bind and the close. The refusal of a kind is the whole of the old
    /// "private recorder" proof: the pass is discarded and replayed old, so every packet of its interval must be
    /// one the old replay repeats exactly.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum PacketKind {
        State,
        Draw,
        ClearFill,
        Nop,
        IbChain,
        /// An exact unpredicated LOAD_CONTEXT_REG_INDEX (a pair load): its table is copied at the bind and re-read at
        /// the CP's read point, so every loaded value is a compared read.
        PairLoad,
        WriteData,
        DmaData,
        CopyData,
        /// Z-pass and other query events.
        ZpassEvent,
        QueryEvent,
        /// A CP write the CPU performed itself while walking the interval.
        CpuCpWrite,
        /// A packet whose kind was not read.
        Unread,
    }

    /// The bind-admission refusal name; a refused kind appends its own (`PacketKind::refusal`).
    pub const BIND_ADMISSION_REFUSED: &str = "bind_admission_refused";

    impl PacketKind {
        /// The whitelist: state, draw, clear fills, NOP, IB chain and pair-load packets. Strict: every kind not named here
        /// refuses, a kind added later included, until it is read and named.
        pub const fn admitted(self) -> bool {
            matches!(self, Self::State | Self::Draw | Self::ClearFill | Self::Nop | Self::IbChain | Self::PairLoad)
        }

        /// `bind_admission_refused` plus the kind (the bare name for an admitted kind).
        pub const fn refusal(self) -> &'static str {
            match self {
                Self::WriteData => "bind_admission_refused_write_data",
                Self::DmaData => "bind_admission_refused_dma_data",
                Self::CopyData => "bind_admission_refused_copy_data",
                Self::ZpassEvent => "bind_admission_refused_zpass_event",
                Self::QueryEvent => "bind_admission_refused_query_event",
                Self::CpuCpWrite => "bind_admission_refused_cpu_cp_write",
                Self::Unread => "bind_admission_refused_unread",
                Self::State | Self::Draw | Self::ClearFill | Self::Nop | Self::IbChain | Self::PairLoad => BIND_ADMISSION_REFUSED,
            }
        }
    }

    /// Admits the interval's packet kinds (every kind the walk read from the bind to the close). An empty list is
    /// an unread interval and refuses.
    pub fn admit_bind(kinds: &[PacketKind]) -> Result<(), &'static str> {
        if kinds.is_empty() { return Err(PacketKind::Unread.refusal()); }
        kinds.iter().find(|kind| !kind.admitted()).map_or(Ok(()), |kind| Err(kind.refusal()))
    }

    #[cfg(debug_assertions)]
    thread_local! {
        /// Open pass windows and close entries on this thread.
        static GATE: Cell<[u32; 2]> = const { Cell::new([0; 2]) };
    }

    #[cfg(debug_assertions)]
    fn gate_add(at: usize, up: bool) {
        GATE.with(|gate| {
            let mut counts = gate.get();
            counts[at] = if up { counts[at] + 1 } else { counts[at] - 1 };
            gate.set(counts);
        });
    }

    /// Debug assert that no Vulkan handle is taken while a pass window is open and its close has not been entered.
    /// Every resolve of a whole pass (attachment, views, placements, samplers, sampled and stencil lists) calls
    /// this. Outside a window (every other part) it passes; release builds compile it away.
    #[inline(always)]
    pub(in crate::gpu::native_pass) fn gate(what: &str) {
        #[cfg(debug_assertions)]
        {
            let [open, closing] = GATE.with(Cell::get);
            assert!(open == 0 || closing > 0, "Vulkan handle taken before the pass close: {what}");
        }
        #[cfg(not(debug_assertions))]
        let _ = what;
    }

    /// A whole pass between its bind and its close or discard. Only an armed pass makes one. Nothing is recorded
    /// and no handle is taken while it is open; `close` is the one entry to resolving.
    #[must_use]
    pub struct PassWindow {
        _thread: PhantomData<*const ()>,
    }

    impl PassWindow {
        pub fn open() -> Self {
            #[cfg(debug_assertions)]
            gate_add(0, true);
            Self { _thread: PhantomData }
        }

        /// The close-time call chain: the backing recheck first, then `resolve`, which gets the entry proof that
        /// `SpotPlan::resolve` needs. A refused recheck never reaches `resolve`, so no handle is taken for a pass
        /// whose backing changed.
        pub fn close<R>(&self, backing_recheck: impl FnOnce() -> Result<(), &'static str>,
            resolve: impl FnOnce(&CloseEntry) -> Result<R, &'static str>,
        ) -> Result<R, &'static str> {
            let entry = CloseEntry::enter();
            backing_recheck()?;
            resolve(&entry)
        }
    }

    impl Drop for PassWindow {
        fn drop(&mut self) {
            #[cfg(debug_assertions)]
            gate_add(0, false);
        }
    }

    /// Proof that the close was entered (made only by `PassWindow::close`).
    pub struct CloseEntry {
        _thread: PhantomData<*const ()>,
    }

    impl CloseEntry {
        fn enter() -> Self {
            #[cfg(debug_assertions)]
            gate_add(1, true);
            Self { _thread: PhantomData }
        }
    }

    impl Drop for CloseEntry {
        fn drop(&mut self) {
            #[cfg(debug_assertions)]
            gate_add(1, false);
        }
    }

    // Wire shape of exec::rres::handback. Integration supplies BackingHold and
    // ProvenTarget from the R-RES lane, then moves these values into its types.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Proved<T> { Yes(T), Absent, Unproved(&'static str) }

    impl<T> Proved<T> {
        fn require(self, refusal: &'static str) -> Result<T, &'static str> {
            match self { Self::Yes(value) => Ok(value), _ => Err(refusal) }
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
    pub struct DrawPos { pub batch: u64, pub uses: u64 }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct FillPos { pub base: u64, pub len: u64, pub word: u32 }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct GuestRange { pub base: u64, pub len: u64 }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct ResolveTarget { pub key: ImageKey }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct ClearValue(pub [u32; 2]);

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct AspectOps {
        pub load: vk::AttachmentLoadOp,
        pub store: vk::AttachmentStoreOp,
        pub written: bool,
        pub preserved_input: Proved<()>,
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct ClearCapture {
        pub pass_id: u64,
        pub fills: Vec<FillPos>,
        pub complete: bool,
        pub value: ClearValue,
        pub aspects: vk::ImageAspectFlags,
        pub layers: Range<u32>,
        pub owner_key: ImageKey,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct HtileState { pub base: u64, pub owner: ImageKey, pub clear_words: [u32; 2], pub bind_frame: u64 }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Consumer {
        pub aspect: vk::ImageAspectFlags,
        pub queue: u32,
        pub pos: DrawPos,
        pub writes: bool,
        pub submit_after: Proved<()>,
    }

    #[derive(Debug)]
    pub struct PassRecord<BackingHold, ProvenTarget> {
        pub hold: BackingHold,
        pub target: ProvenTarget,
        pub area: Proved<vk::Rect2D>,
        pub layers: Proved<Range<u32>>,
        pub samples: Proved<vk::SampleCountFlags>,
        pub resolve: Proved<ResolveTarget>,
        pub depth: Proved<AspectOps>,
        pub stencil: Proved<AspectOps>,
        pub setup_clear: Proved<ClearCapture>,
        pub htile: Proved<HtileState>,
        pub last_draw: Proved<DrawPos>,
        pub consumers: Proved<Vec<Consumer>>,
        pub feed_gen: Proved<u64>,
        pub guest_writes: Proved<Vec<GuestRange>>,
    }

    impl PassRecord<(), ()> {
        /// Supply the exact target and its hold from the same attachment join
        /// used for preparation. This moves the preallocated record.
        pub fn with_backing<H, T>(self, hold: H, target: T) -> PassRecord<H, T> {
            let Self { area, layers, samples, resolve, depth, stencil, setup_clear, htile,
                last_draw, consumers, feed_gen, guest_writes, .. } = self;
            PassRecord { hold, target, area, layers, samples, resolve, depth, stencil, setup_clear, htile,
                last_draw, consumers, feed_gen, guest_writes }
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    pub struct ClearBounds { pub slices: [u32; 2], pub mips: [u32; 2] }

    /// Capture's copied request, executed clear outcome and normalized ranges,
    /// joined to the protected consumed interval. The fill decoder must prove
    /// every fill's destination, byte length and word at its consumed position.
    pub struct ExecutedClear<'a> {
        pub ordinal: u64,
        pub flags: u32,
        pub request_depth: u32,
        pub request_stencil: u32,
        pub encoded_depth: u32,
        pub copied_aspects: u32,
        pub requested: ClearBounds,
        pub clamped: ClearBounds,
        /// Every part of the clamped range is covered by the consumed fills.
        pub complete: bool,
        pub value: ClearValue,
        pub owner_key: ImageKey,
        pub fills: &'a [FillPos],
    }

    /// The attachment as the register words and generations prove it. No Vulkan handle: the view and image are
    /// resolved at the close (`SpotPlan::resolve`), after the backing recheck.
    pub struct CheckedAttachment {
        pub bind_serial: u64,
        pub key: ImageKey,
        pub game: area::GameView,
        pub native: area::NativeView,
        /// Known layout of the view and any explicit clear range at entry,
        /// including the proved prior execution/layout of those subresources.
        pub layout: Proved<vk::ImageLayout>,
        pub transfer_dst: Proved<()>,
        pub stencil_span: Proved<GuestRange>,
        pub htile_span: Proved<GuestRange>,
    }

    /// The attachment's handles, looked up at the close.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct ResolvedAttachment {
        pub view: vk::ImageView,
        pub image: vk::Image,
    }

    #[derive(Clone, Copy)]
    pub enum Event {
        /// The exact lowered bindings, state and draw commands at this member,
        /// priced with a cold opener on the first draw after each split.
        Draw { ordinal: u64, budget: NativeBudget },
        Split { ordinal: u64 },
    }

    /// All positions use the same executed stream, including consumed indirect
    /// and pair-table occurrences. The producer proves the scope starts closed,
    /// its input hazards complete, and no work is owed between these events.
    /// The bind, clear, draws and fade return belong to one graphics submission.
    pub struct Boundary<'a> {
        pub bind: u64,
        pub close: u64,
        pub events: &'a [Event],
        pub last_draw: DrawPos,
        /// The plain graphics recorder that will own this pass. The boundary
        /// proof excludes extra finish ops such as segment timestamp stamps.
        pub queue: u32,
        /// Every packet kind of the interval from the bind to the close (`admit_bind`).
        pub admission: &'a [PacketKind],
    }

    /// Projection of SpotPassCapture and the consumed-state join.
    pub struct SpotInput<'a> {
        pub pass_id: u64,
        pub bind_serial: Proved<u64>,
        /// The producer's fade-return hook site. Boundary carries the joined
        /// close ordinal in the consumed stream.
        pub fade_return: Proved<u64>,
        pub attachment: Proved<CheckedAttachment>,
        /// All eight reaching colour slots, including any cached skips, are null.
        pub colours_absent: Proved<()>,
        /// Absent only for a proved no-op. A partial helper result stays Yes
        /// with complete=false so it retains its specific refusal.
        pub clear: Proved<ExecutedClear<'a>>,
        pub boundary: Proved<Boundary<'a>>,
        /// Raster samples are proved for every prepared draw in the boundary.
        pub samples: loadop::Samples,
        /// Absent proves that neither a resolve nor a copy is owed.
        pub resolve: Proved<ResolveTarget>,
        /// Proof of valid input over the parts reachable through the image key.
        pub prior_depth: Proved<()>,
        pub prior_stencil: Proved<()>,
        pub draw_depth_written: Proved<bool>,
        pub draw_stencil_written: Proved<bool>,
        pub htile: Proved<HtileState>,
        pub consumers: Proved<&'a [Consumer]>,
        pub feed_gen: Proved<u64>,
        pub guest_writes: Proved<&'a [GuestRange]>,
    }

    /// Everything a Spot pass proves from register words, with no Vulkan handle. `plan.resolve` at the close
    /// builds the commands.
    pub struct PreparedSpot<'a> {
        pub plan: SpotPlan<'a>,
        pub handback: PassRecord<(), ()>,
    }

    pub struct SpotPlan<'a> {
        boundary: Boundary<'a>,
        attachment: CheckedAttachment,
        area: area::RenderingArea,
        stencil_bound: bool,
        clear: loadop::SpotClear,
        clear_at: Option<u64>,
        budget: NativeBudget,
    }

    /// The SGPR ring's room (bytes) for the pass: what it needs and what the batch has left.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct SgprRoom {
        pub need: usize,
        pub free: usize,
    }

    /// Placeholders that give the plan its shape and budget before the close. Never recorded, never a resource.
    fn shape_handles() -> ResolvedAttachment {
        ResolvedAttachment { view: vk::ImageView::from_raw(1), image: vk::Image::from_raw(1) }
    }

    impl<'a> SpotPlan<'a> {
        /// The commands and arena words the pass takes in the batch list, handle-free.
        pub fn budget(&self) -> NativeBudget { self.budget }

        /// Whether the current batch has room for the pass: `sgpr_room_short` or `defer_room_short`. Pure: it
        /// reads and records nothing. A short batch is ended and the probe repeated on the fresh one.
        pub fn probe_room(&self, cb: vk::CommandBuffer, sgpr: SgprRoom) -> Result<(), &'static str> {
            if sgpr.need > sgpr.free { return Err(super::Refusal::SgprRoomShort.name()); }
            defer::native_probe(cb.as_raw(), self.budget).map_err(|error| super::room_error(error).name())
        }

        /// The close-time resolve (F1): the attachment's view and image are looked up now, by the caller's
        /// `resolver`, inside `PassWindow::close` and after its backing recheck. A texture rebuilt since its
        /// draw is read as it is at the close.
        pub fn resolve(&self, _entry: &CloseEntry,
            resolver: impl FnOnce(&CheckedAttachment) -> Result<ResolvedAttachment, &'static str>,
        ) -> Result<SpotRendering<'a>, &'static str> {
            gate("attachment");
            let handles = resolver(&self.attachment)?;
            if handles.view.is_null() || handles.image.is_null() { return Err(ATTACHMENTS); }
            let rendering = render(&self.boundary, &handles, &self.area, self.stencil_bound, self.clear, self.clear_at)?;
            debug_assert_eq!(rendering.budget, self.budget);
            Ok(rendering)
        }
    }

    struct Scope {
        before: NativeRenderingCommands,
        draws: Range<usize>,
    }

    pub struct SpotRendering<'a> {
        scopes: Vec<Scope>,
        events: &'a [Event],
        budget: NativeBudget,
    }

    fn budget(a: NativeBudget, b: NativeBudget) -> Result<NativeBudget, &'static str> {
        super::add(a, b).map_err(|r| r.name())
    }

    pub fn prepare_spot<'a>(input: impl FnOnce() -> Result<SpotInput<'a>, &'static str>)
        -> Result<Option<PreparedSpot<'a>>, &'static str>
    {
        prepare_if(requested_at_boot(), input)
    }

    /// `prepare_spot` as an armed boot runs it (the tests' process never requests the native hooks).
    #[cfg(test)]
    pub(in crate::gpu::native_pass) fn prepare_spot_armed<'a>(input: impl FnOnce() -> Result<SpotInput<'a>, &'static str>)
        -> Result<Option<PreparedSpot<'a>>, &'static str>
    {
        prepare_if(true, input)
    }

    fn prepare_if<'a>(armed: bool, input: impl FnOnce() -> Result<SpotInput<'a>, &'static str>)
        -> Result<Option<PreparedSpot<'a>>, &'static str>
    {
        if !armed { return Ok(None); }
        prepare(input()?).map(Some)
    }

    fn prepare(input: SpotInput<'_>) -> Result<PreparedSpot<'_>, &'static str> {
        let attachment = input.attachment.require(ATTACHMENTS)?;
        input.colours_absent.require(ATTACHMENTS)?;
        let key = attachment.key;
        if input.bind_serial.require(ATTACHMENTS)? != attachment.bind_serial { return Err(ATTACHMENTS); }
        let area = area::project_spot(attachment.game, attachment.native, key).map_err(|r| r.name())?;
        let stencil_bound = match (crate::gpu::images::has_stencil(key.format), attachment.stencil_span) {
            (false, Proved::Absent) => false,
            (true, Proved::Yes(span)) if span.base != 0 && span.len != 0 && span.base.checked_add(span.len).is_some() => true,
            _ => return Err(ATTACHMENTS),
        };
        let clear = match input.clear {
            Proved::Yes(clear) if clear.complete => Some(clear),
            Proved::Yes(_) => return Err(PARTIAL),
            Proved::Absent => None,
            Proved::Unproved(_) => return Err(CLEAR_ORDER),
        };
        let boundary = input.boundary.require(ORDER)?;
        if input.fade_return.require(ORDER)? != FADE_RETURN { return Err(ORDER); }
        admit_bind(boundary.admission)?;
        if boundary.queue != QUEUE_GRAPHICS || attachment.layout != Proved::Yes(vk::ImageLayout::GENERAL) {
            return Err("depth_layout_unknown");
        }
        let drained = match input.resolve {
            Proved::Absent => Some(true),
            Proved::Yes(_) => Some(false),
            Proved::Unproved(_) => None,
        };
        let samples = loadop::single_sample_no_resolve(input.samples, drained).map_err(|r| r.name())?;
        let htile_span = match (input.htile, attachment.htile_span) {
            (Proved::Absent, Proved::Absent) => None,
            (Proved::Yes(htile), Proved::Yes(span)) if htile.owner == key && htile.base == span.base
                && span.base != 0 && span.len != 0 && span.base.checked_add(span.len).is_some() => Some((htile, span)),
            _ => return Err(HTILE),
        };
        let (range, setup_clear) = match clear.as_ref() {
            None => (None, Proved::Absent),
            Some(clear) => {
                let (htile, span) = htile_span.ok_or(HTILE)?;
                let range = clear_range(clear, key, htile, span)?;
                if !(boundary.bind..boundary.close).contains(&clear.ordinal) { return Err(CLEAR_ORDER); }
                let layers = range.base_array_layer..range.base_array_layer + range.layer_count;
                (Some(range), Proved::Yes(ClearCapture { pass_id: input.pass_id, fills: clear.fills.to_vec(),
                    complete: clear.complete, value: clear.value, aspects: range.aspect_mask, layers, owner_key: key }))
            }
        };
        let clear_mode = loadop::spot_clear(&area, range);
        if matches!(clear_mode, loadop::SpotClear::Range(_)) { attachment.transfer_dst.require(ORDER)?; }
        let load = clear_mode.depth_load();
        let preserved_input = if load == vk::AttachmentLoadOp::CLEAR && key.layers == 1 && key.levels == 1 {
            Proved::Absent
        } else {
            input.prior_depth.require(CONTENTS)?;
            Proved::Yes(())
        };
        let clear_writes_view = range.is_some_and(|range| {
            (range.base_mip_level..range.base_mip_level + range.level_count).contains(&area.mips.start)
                && (range.base_array_layer..range.base_array_layer + range.layer_count).contains(&area.slices.start)
        });
        let depth = Proved::Yes(AspectOps { load, store: vk::AttachmentStoreOp::STORE,
            written: clear_writes_view || input.draw_depth_written.require(CONTENTS)?, preserved_input });
        let stencil = if stencil_bound {
            input.prior_stencil.require(CONTENTS)?;
            Proved::Yes(AspectOps { load: vk::AttachmentLoadOp::LOAD, store: vk::AttachmentStoreOp::STORE,
                written: input.draw_stencil_written.require(CONTENTS)?, preserved_input: Proved::Yes(()) })
        } else {
            Proved::Absent
        };
        let consumers = match input.consumers {
            Proved::Absent => Proved::Absent,
            Proved::Yes(consumers) => {
                let aspects = crate::gpu::images::aspects(key.format);
                // Stage 1 owns one graphics submission. Cross-queue transfer
                // belongs to the later join even when submit_after is proved.
                if consumers.iter().any(|c| c.aspect.is_empty() || !aspects.contains(c.aspect)
                    || c.queue != boundary.queue || c.pos <= boundary.last_draw)
                {
                    return Err(QUEUE);
                }
                Proved::Yes(consumers.to_vec())
            }
            Proved::Unproved(_) => return Err(QUEUE),
        };
        if matches!(input.feed_gen, Proved::Unproved(_)) { return Err("depth_feed_order_unproved"); }
        let guest_writes = match input.guest_writes {
            Proved::Absent => Proved::Absent,
            Proved::Yes([]) => Proved::Yes(Vec::new()),
            _ => return Err("guest_writeback_unproved"),
        };
        // The shape pass proves order and prices the pass with placeholder handles; the close builds it again.
        let clear_at = clear.map(|c| c.ordinal);
        let budget = render(&boundary, &shape_handles(), &area, stencil_bound, clear_mode, clear_at)?.budget;
        let handback = PassRecord { hold: (), target: (), area: Proved::Yes(area.area), layers: Proved::Yes(area.slices.clone()),
            samples: Proved::Yes(samples), resolve: input.resolve, depth, stencil, setup_clear, htile: input.htile,
            last_draw: Proved::Yes(boundary.last_draw), consumers, feed_gen: input.feed_gen, guest_writes };
        let plan = SpotPlan { boundary, attachment, area, stencil_bound, clear: clear_mode, clear_at, budget };
        Ok(PreparedSpot { plan, handback })
    }

    fn clear_range(clear: &ExecutedClear<'_>, key: ImageKey, htile: HtileState, span: GuestRange)
        -> Result<vk::ImageSubresourceRange, &'static str>
    {
        if clear.fills.is_empty() { return Err(PARTIAL); }
        if clear.flags != 2 || clear.request_depth != 1.0f32.to_bits() || clear.request_stencil != 0
            || clear.copied_aspects != 1 || clear.encoded_depth != 0 || clear.value.0[0] != clear.encoded_depth
            || clear.value.0 != htile.clear_words
            || clear.owner_key != key || clear.requested != clear.clamped
            || clear.fills.iter().any(|f| f.len == 0 || f.base < span.base
                || f.base.checked_add(f.len).is_none_or(|end| end > span.base + span.len))
        {
            return Err(CLEAR_ORDER);
        }
        let ClearBounds { slices: [layer, last_layer], mips: [mip, last_mip] } = clear.clamped;
        if layer > last_layer || last_layer >= key.layers || mip > last_mip || last_mip >= key.levels {
            return Err(CLEAR_ORDER);
        }
        Ok(vk::ImageSubresourceRange::default().aspect_mask(DEPTH)
            .base_array_layer(layer).layer_count(last_layer - layer + 1)
            .base_mip_level(mip).level_count(last_mip - mip + 1))
    }

    fn barrier() -> Op {
        use vk::{AccessFlags as A, PipelineStageFlags as S};
        let memory = vk::MemoryBarrier::default().src_access_mask(A::MEMORY_WRITE)
            .dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE);
        Op::Barrier(defer::NativeBarrier { src: S::ALL_COMMANDS, dst: S::ALL_COMMANDS,
            dependency: vk::DependencyFlags::empty(), memory: vec![memory], buffers: Vec::new(), images: Vec::new() })
    }

    fn render<'a>(boundary: &Boundary<'a>, handles: &ResolvedAttachment, area: &area::RenderingArea,
        stencil: bool, clear: loadop::SpotClear, clear_at: Option<u64>,
    ) -> Result<SpotRendering<'a>, &'static str> {
        let begin = |load| Op::Begin(defer::NativeBegin {
            flags: vk::RenderingFlags::empty(), area: area.area, layers: area.layers, view_mask: area.view_mask,
            depth: loadop::SpotClear::attachment(handles.view, load),
            stencil: stencil.then(|| loadop::SpotClear::attachment(handles.view, vk::AttachmentLoadOp::LOAD)),
        });
        let mut commands = vec![barrier()];
        if let loadop::SpotClear::Range(range) = clear {
            let value = vk::ClearDepthStencilValue { depth: 0.0, stencil: 0 };
            commands.push(Op::ClearDepth(handles.image, vk::ImageLayout::GENERAL, value, vec![range]));
            commands.push(barrier());
        }
        commands.push(begin(clear.depth_load()));
        let mut scopes = Vec::new();
        let mut total = defer::NATIVE_DEPTH_CLOSE_BUDGET;
        let mut start = 0;
        let mut next = match clear_at {
            Some(at) => at.checked_add(1).ok_or(CLEAR_ORDER)?,
            None => boundary.bind,
        };
        for (index, event) in boundary.events.iter().enumerate() {
            let ordinal = match *event {
                Event::Draw { ordinal, .. } | Event::Split { ordinal } => ordinal,
            };
            if ordinal < next {
                return Err(if index == 0 && clear_at.is_some() { CLEAR_ORDER } else { ORDER });
            }
            if ordinal >= boundary.close { return Err(ORDER); }
            next = ordinal + 1;
            match *event {
                Event::Draw { budget: draw, .. } if draw.ops != 0 => total = budget(total, draw)?,
                Event::Draw { .. } => return Err(ORDER),
                Event::Split { .. } => {
                    if index == start { return Err(ORDER); }
                    let before = NativeRenderingCommands::new(start != 0, commands).ok_or(ORDER)?;
                    total = budget(total, before.budget())?;
                    scopes.push(Scope { before, draws: start..index });
                    start = index + 1;
                    commands = vec![Op::End, barrier(), begin(vk::AttachmentLoadOp::LOAD)];
                }
            }
        }
        if start == boundary.events.len() { return Err(ORDER); }
        let before = NativeRenderingCommands::new(start != 0, commands).ok_or(ORDER)?;
        total = budget(total, before.budget())?;
        scopes.push(Scope { before, draws: start..boundary.events.len() });
        Ok(SpotRendering { scopes, events: boundary.events, budget: total })
    }

    impl SpotRendering<'_> {
        pub fn reserve_spot(&self, cb: vk::CommandBuffer) -> Result<defer::NativeReservation, &'static str> {
            defer::NativeReservation::reserve(cb.as_raw(), self.budget).map_err(|error| super::room_error(error).name())
        }

        /// Call before the guarded backing/pass CAS. Dropping a lost claim
        /// leaves the list at its reserved origin.
        pub fn hold_spot(&self, room: defer::NativeReservation) -> Result<HeldSpotPass<'_>, &'static str> {
            // Every Spot suffix starts with its leading global barrier (`render`).
            let append = room.hold_pass_led(self.budget).map_err(|error| super::room_error(error).name())?;
            Ok(HeldSpotPass { plan: self, append })
        }
    }

    pub struct HeldSpotPass<'a> {
        plan: &'a SpotRendering<'a>,
        append: defer::NativePassAppend,
    }

    impl HeldSpotPass<'_> {
        /// The claim won. Append prepared draws via the held list only. The
        /// callback receives executed ordinal and whether it needs a cold opener,
        /// and returns the draw's position (batch and uses), which the recording
        /// keeps for the last draw. The integration keeps executor notes
        /// provisional alongside this list.
        pub fn record_spot_draws(mut self, mut draw: impl FnMut(vk::CommandBuffer, u64, bool) -> DrawPos)
            -> FinishedSpotDraws
        {
            let cb = self.append.cb();
            let mut last = None;
            for scope in &self.plan.scopes {
                self.append.append_rendering(&scope.before);
                for (index, event) in self.plan.events[scope.draws.clone()].iter().enumerate() {
                    let Event::Draw { ordinal, .. } = *event else { unreachable!("validated Spot scope"); };
                    last = Some((ordinal, draw(cb, ordinal, index == 0)));
                }
            }
            FinishedSpotDraws { append: self.append, last }
        }
    }

    /// What the recorded suffix says before its close: the last draw's executed ordinal and position, and the
    /// suffix's own facts (its last Begin, the op index of its last draw). A hand-back recorder is built from it.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct SpotSuffix {
        pub last_ordinal: u64,
        pub last_draw: DrawPos,
        pub facts: defer::SuffixFacts,
    }

    pub struct FinishedSpotDraws {
        append: defer::NativePassAppend,
        last: Option<(u64, DrawPos)>,
    }

    impl FinishedSpotDraws {
        /// Wire to finish_native_depth with this pass's own final rendering
        /// instance still open. `finish` gets the suffix read back from the
        /// list (last draw, last Begin view) and records the close.
        pub fn finish_spot<T>(self, finish: impl FnOnce(vk::CommandBuffer, &SpotSuffix) -> Result<T, &'static str>)
            -> Result<FinishedSpot<T>, &'static str>
        {
            let (last_ordinal, last_draw) = self.last.ok_or("handback_commit_unproved")?;
            let suffix = SpotSuffix { last_ordinal, last_draw, facts: self.append.suffix_facts() };
            let done = finish(self.append.cb(), &suffix)?;
            self.append.check_complete().map_err(|_| "handback_commit_unproved")?;
            Ok(FinishedSpot { append: self.append, done })
        }
    }

    pub struct FinishedSpot<T> { append: defer::NativePassAppend, done: T }

    impl<T> FinishedSpot<T> {
        /// Wire to publish_native_depth. A refusal discards the whole suffix.
        /// The caller restores provisional executor notes and releases the claim
        /// on refusal. CP replay and bind invalidation follow successful publish.
        pub fn publish_spot(self, publish: impl FnOnce(&T) -> Result<(), &'static str>) -> Result<T, &'static str> {
            publish(&self.done)?;
            self.append.published();
            Ok(self.done)
        }
    }

    #[cfg(test)]
    pub(in crate::gpu::native_pass) mod tests {
        use super::{Proved::*, *};

        const FILL: FillPos = FillPos { base: 0x1000, len: 0x80, word: 0x8a6c_001b };
        const DRAW_OPS: NativeBudget = NativeBudget { ops: 1, words: 0 };
        pub(in crate::gpu::native_pass) const DRAW: Event = Event::Draw { ordinal: 23, budget: DRAW_OPS };
        const SPLIT: Event = Event::Split { ordinal: 24 };
        const DRAW_2: Event = Event::Draw { ordinal: 25, budget: DRAW_OPS };
        const BOUNDS: ClearBounds = ClearBounds { slices: [0, 0], mips: [0, 0] };
        pub(in crate::gpu::native_pass) const LAST: DrawPos = DrawPos { batch: 8, uses: 35 };
        const CONSUMER: Consumer = Consumer {
            aspect: DEPTH, queue: 0, pos: DrawPos { batch: 8, uses: 36 }, writes: false, submit_after: Absent,
        };
        const ADMITTED: [PacketKind; 6] =
            [PacketKind::State, PacketKind::Draw, PacketKind::ClearFill, PacketKind::Nop, PacketKind::IbChain, PacketKind::PairLoad];

        fn handles(view: u64, image: u64) -> ResolvedAttachment {
            ResolvedAttachment { view: vk::ImageView::from_raw(view), image: vk::Image::from_raw(image) }
        }

        /// The close: the window's call chain with the attachment resolved to view 5 and image 6.
        fn close_plan<'a>(plan: &SpotPlan<'a>) -> SpotRendering<'a> {
            let window = PassWindow::open();
            window.close(|| Ok(()), |entry| plan.resolve(entry, |_| Ok(handles(5, 6)))).unwrap()
        }

        fn rendered(facts: SpotInput<'_>) -> (SpotRendering<'_>, PassRecord<(), ()>) {
            let PreparedSpot { plan, handback } = prepare(facts).unwrap();
            (close_plan(&plan), handback)
        }

        pub(in crate::gpu::native_pass) fn input(events: &[Event], layers: u32, slice: u32) -> SpotInput<'_> {
            let key = ImageKey { base: 0x8000, format: vk::Format::D32_SFLOAT_S8_UINT, width: 96, height: 64,
                levels: 1, layers, ty3d: false, cube: false };
            let extent = Some(vk::Extent2D { width: 96, height: 64 });
            let selection = area::ViewSelection { mip_level: 0, base_layer: slice, layer_count: 1 };
            let native_range = vk::ImageSubresourceRange::default()
                .aspect_mask(DEPTH | vk::ImageAspectFlags::STENCIL).level_count(1).base_array_layer(slice).layer_count(1);
            SpotInput {
                pass_id: 902,
                bind_serial: Yes(2),
                fade_return: Yes(FADE_RETURN),
                attachment: Yes(CheckedAttachment {
                    bind_serial: 2, key,
                    game: area::GameView { extent, range: area::TitleRange::Base(Some(selection)) },
                    native: area::NativeView { extent, range: Some(native_range) },
                    layout: Yes(vk::ImageLayout::GENERAL), transfer_dst: Yes(()),
                    stencil_span: Yes(GuestRange { base: 0x10000, len: 0x100 }),
                    htile_span: Yes(GuestRange { base: FILL.base, len: 0x100 }),
                }),
                colours_absent: Yes(()),
                clear: Yes(ExecutedClear { ordinal: 22, flags: 2, request_depth: 1.0f32.to_bits(), request_stencil: 0,
                    encoded_depth: 0, copied_aspects: 1, requested: BOUNDS, clamped: BOUNDS, complete: true,
                    value: ClearValue([0, 17]), owner_key: key, fills: &[FILL] }),
                boundary: Yes(Boundary { bind: 20, close: 30, events, last_draw: LAST, queue: 0, admission: &ADMITTED }),
                samples: loadop::Samples { constructor_selector: Some(0), view: Some(vk::SampleCountFlags::TYPE_1),
                    raster: Some(vk::SampleCountFlags::TYPE_1) },
                resolve: Absent,
                prior_depth: Yes(()),
                prior_stencil: Yes(()),
                draw_depth_written: Yes(true),
                draw_stencil_written: Yes(false),
                htile: Yes(HtileState { base: FILL.base, owner: key, clear_words: [0, 17], bind_frame: 99 }),
                consumers: Yes(&[CONSUMER]),
                feed_gen: Yes(71),
                guest_writes: Absent,
            }
        }

        fn expect_begin(begin: &defer::NativeBegin, load: vk::AttachmentLoadOp) {
            assert_eq!((begin.layers, begin.view_mask), (1, 0));
            assert_eq!(begin.area.offset, vk::Offset2D { x: 0, y: 0 });
            assert_eq!(begin.depth.load_op, load);
            let stencil = begin.stencil.unwrap();
            assert_eq!(stencil.load_op, vk::AttachmentLoadOp::LOAD);
            for attachment in [begin.depth, stencil] {
                assert_eq!(attachment.resolve_mode, vk::ResolveModeFlags::NONE);
                assert_eq!(attachment.store_op, vk::AttachmentStoreOp::STORE);
            }
        }

        #[test]
        fn c2w_spot_full_cover_and_handback() {
            let mut facts = input(&[DRAW], 1, 0);
            facts.prior_depth = Unproved("the clear defines all depth pixels");
            let (rendering, handback) = rendered(facts);
            let [Op::Barrier(_), Op::Begin(begin)] = rendering.scopes[0].before.test_ops() else {
                panic!("expected a fused clear")
            };
            expect_begin(begin, vk::AttachmentLoadOp::CLEAR);
            assert_eq!(unsafe { begin.depth.clear_value.depth_stencil.depth }.to_bits(), 0);
            let rec = handback.with_backing(11, 12);
            assert_eq!((rec.hold, rec.target), (11, 12));
            assert_eq!(rec.area, Yes(begin.area));
            assert_eq!(rec.layers, Yes(0..1));
            assert_eq!(rec.samples, Yes(vk::SampleCountFlags::TYPE_1));
            assert_eq!(rec.resolve, Absent);
            assert_eq!(rec.depth, Yes(AspectOps { load: vk::AttachmentLoadOp::CLEAR, store: vk::AttachmentStoreOp::STORE,
                written: true, preserved_input: Absent }));
            assert_eq!(rec.stencil, Yes(AspectOps { load: vk::AttachmentLoadOp::LOAD, store: vk::AttachmentStoreOp::STORE,
                written: false, preserved_input: Yes(()) }));
            let htile = rec.htile.require(HTILE).unwrap();
            assert_eq!(htile.clear_words, [0, 17]);
            assert_eq!(htile.bind_frame, 99);
            assert_eq!(rec.setup_clear, Yes(ClearCapture { pass_id: 902, fills: vec![FILL], complete: true,
                value: ClearValue([0, 17]), aspects: DEPTH, layers: 0..1, owner_key: htile.owner }));
            assert_eq!(rec.last_draw, Yes(LAST));
            assert_eq!(rec.consumers, Yes(vec![CONSUMER]));
            assert_eq!(rec.feed_gen, Yes(71));
            assert_eq!(rec.guest_writes, Absent);
        }

        #[test]
        fn c2w_spot_partial_cover_uses_explicit_depth_only_clear() {
            let facts = SpotInput { draw_depth_written: Yes(false), ..input(&[DRAW], 2, 1) };
            let (rendering, handback) = rendered(facts);
            let [Op::Barrier(_), Op::ClearDepth(image, layout, value, ranges), Op::Barrier(_), Op::Begin(begin)] =
                rendering.scopes[0].before.test_ops() else { panic!("expected an out-of-rendering range clear") };
            assert_eq!((*image, *layout, value.depth.to_bits()), (vk::Image::from_raw(6), vk::ImageLayout::GENERAL, 0));
            assert_eq!(ranges.len(), 1);
            assert_eq!((ranges[0].aspect_mask, ranges[0].base_array_layer, ranges[0].layer_count), (DEPTH, 0, 1));
            expect_begin(begin, vk::AttachmentLoadOp::LOAD);
            assert_eq!(handback.layers, Yes(1..2));
            assert_eq!(handback.setup_clear.require(CLEAR_ORDER).unwrap().layers, 0..1);
            let depth = handback.depth.require(CONTENTS).unwrap();
            assert_eq!(depth.preserved_input, Yes(()));
            assert!(!depth.written);
        }

        #[test]
        fn c2w_spot_split_restarts_with_load() {
            let plan = rendered(input(&[DRAW, SPLIT, DRAW_2], 1, 0)).0;
            assert_eq!(plan.scopes.len(), 2);
            let [Op::End, Op::Barrier(_), Op::Begin(begin)] = plan.scopes[1].before.test_ops() else {
                panic!("expected a cold scope restart")
            };
            expect_begin(begin, vk::AttachmentLoadOp::LOAD);
            assert_eq!(plan.scopes[0].before.planned().clears, 1);
            assert_eq!(plan.scopes[1].before.planned().clears, 0);
        }

        #[test]
        fn c2w_spot_no_op_loads_the_existing_depth() {
            let mut facts = input(&[DRAW], 1, 0);
            facts.clear = Absent;
            facts.draw_depth_written = Yes(false);
            let (rendering, handback) = rendered(facts);
            assert_eq!(handback.setup_clear, Absent);
            assert_eq!(handback.depth, Yes(AspectOps { load: vk::AttachmentLoadOp::LOAD, store: vk::AttachmentStoreOp::STORE,
                written: false, preserved_input: Yes(()) }));
            assert_eq!(rendering.scopes[0].before.planned().clears, 0);
        }

        #[test]
        fn c2w_spot_refuses_unproved_and_unsupported_facts() {
            let facts = || input(&[DRAW], 1, 0);
            let refuse = |facts, name| assert_eq!(prepare(facts).err(), Some(name));
            let unknown = "unread";
            refuse(SpotInput { attachment: Unproved(unknown), ..facts() }, ATTACHMENTS);
            refuse(SpotInput { colours_absent: Unproved(unknown), ..facts() }, ATTACHMENTS);
            refuse(SpotInput { bind_serial: Yes(3), ..facts() }, ATTACHMENTS);
            let mut f = facts();
            let Yes(ref mut attachment) = f.attachment else { unreachable!() };
            attachment.stencil_span = Unproved(unknown);
            refuse(f, ATTACHMENTS);
            refuse(SpotInput { clear: Unproved(unknown), ..facts() }, CLEAR_ORDER);
            refuse(SpotInput { boundary: Unproved(unknown), ..facts() }, ORDER);
            refuse(SpotInput { fade_return: Unproved(unknown), ..facts() }, ORDER);
            refuse(SpotInput { fade_return: Yes(30), ..facts() }, ORDER);
            refuse(SpotInput { prior_stencil: Unproved(unknown), ..facts() }, CONTENTS);
            refuse(SpotInput { htile: Unproved(unknown), ..facts() }, HTILE);
            refuse(SpotInput { consumers: Unproved(unknown), ..facts() }, QUEUE);
            let other_queue = [Consumer { queue: 1, submit_after: Unproved(unknown), ..CONSUMER }];
            refuse(SpotInput { consumers: Yes(&other_queue), ..facts() }, QUEUE);
            refuse(SpotInput { feed_gen: Unproved(unknown), ..facts() }, "depth_feed_order_unproved");
            refuse(SpotInput { guest_writes: Unproved(unknown), ..facts() }, "guest_writeback_unproved");
            refuse(SpotInput { guest_writes: Yes(&[GuestRange { base: 0x8000, len: 4 }]), ..facts() }, "guest_writeback_unproved");
            refuse(SpotInput { resolve: Unproved(unknown), ..facts() }, "reaching_attachment_resolve_operation");
            let mut f = facts();
            f.samples.raster = None;
            refuse(f, "sample_count_unread");
            let mut f = facts();
            f.samples.raster = Some(vk::SampleCountFlags::TYPE_2);
            refuse(f, "sample_count_differs");
            let mut f = facts();
            let Yes(ref mut boundary) = f.boundary else { unreachable!() };
            boundary.queue = 1;
            refuse(f, "depth_layout_unknown");
            let mut f = facts();
            let Yes(ref mut attachment) = f.attachment else { unreachable!() };
            attachment.layout = Unproved(unknown);
            refuse(f, "depth_layout_unknown");
            let mut f = facts();
            let Yes(ref mut clear) = f.clear else { unreachable!() };
            clear.complete = false;
            refuse(f, PARTIAL);
            let mut f = facts();
            let Yes(ref mut clear) = f.clear else { unreachable!() };
            clear.clamped.slices[1] = 1;
            refuse(f, CLEAR_ORDER);
            let mut f = facts();
            let Yes(ref mut clear) = f.clear else { unreachable!() };
            clear.encoded_depth = (-0.0f32).to_bits();
            refuse(f, CLEAR_ORDER);
            let mut f = facts();
            let Yes(ref mut clear) = f.clear else { unreachable!() };
            clear.ordinal = 23;
            refuse(f, CLEAR_ORDER);
            refuse(input(&[DRAW, SPLIT], 1, 0), ORDER);
            refuse(SpotInput { prior_depth: Unproved(unknown), ..input(&[DRAW], 2, 1) }, CONTENTS);
            refuse(SpotInput { draw_depth_written: Unproved(unknown), ..input(&[DRAW], 2, 1) }, CONTENTS);
        }

        #[test]
        fn c2w_spot_off_does_not_read_capture_or_touch_list() {
            assert_eq!(defer::native_snapshot(), None);
            assert!(prepare_if(false, || panic!("off must not read capture")).unwrap().is_none());
            assert_eq!(defer::native_snapshot(), None);
        }

        #[test]
        fn c2w_pba_off_records_nothing_and_changes_nothing() {
            let cb = vk::CommandBuffer::from_raw(95);
            defer::claim([cb, vk::CommandBuffer::from_raw(96)]);
            assert!(defer::checkpoint(cb, 1));
            let (snap, image) = (defer::native_snapshot().unwrap(), defer::native_image().unwrap());
            // Off: no capture read, no plan, no window, no room check, no handle gate state.
            assert!(prepare_if(false, || panic!("off must not read capture")).unwrap().is_none());
            assert_eq!(defer::native_snapshot(), Some(snap));
            assert_eq!(defer::native_image(), Some(image));
            gate("off");
            // The room probe and the draw-time part path leave the list alone as well.
            let on = prepare(input(&[DRAW], 1, 0)).unwrap().plan;
            assert_eq!(on.probe_room(cb, SgprRoom { need: 0, free: 0 }), Ok(()));
            assert_eq!(defer::native_snapshot(), Some(snap));
            let _ = defer::release();
        }

        #[test]
        fn c2w_pba_bind_admission_is_a_strict_whitelist() {
            use PacketKind::*;
            for kind in ADMITTED {
                assert_eq!(admit_bind(&[kind]), Ok(()));
            }
            assert_eq!(admit_bind(&ADMITTED), Ok(()));
            assert!(ADMITTED.contains(&PairLoad) && PairLoad.admitted());
            assert_eq!(PairLoad.refusal(), BIND_ADMISSION_REFUSED);
            assert_eq!(admit_bind(&[State, PairLoad, Draw]), Ok(()));
            for (kind, name) in [(WriteData, "bind_admission_refused_write_data"), (DmaData, "bind_admission_refused_dma_data"),
                (CopyData, "bind_admission_refused_copy_data"), (ZpassEvent, "bind_admission_refused_zpass_event"),
                (QueryEvent, "bind_admission_refused_query_event"), (CpuCpWrite, "bind_admission_refused_cpu_cp_write"),
                (Unread, "bind_admission_refused_unread")]
            {
                assert!(!kind.admitted());
                assert_eq!(kind.refusal(), name);
                assert!(name.starts_with(BIND_ADMISSION_REFUSED));
                assert_eq!(admit_bind(&[State, Draw, kind, Nop]), Err(name));
                let mut facts = input(&[DRAW], 1, 0);
                let kinds = [State, kind];
                let Yes(ref mut boundary) = facts.boundary else { unreachable!() };
                boundary.admission = &kinds;
                assert_eq!(prepare(facts).err(), Some(name));
            }
            // An interval with no kinds read is unread.
            assert_eq!(admit_bind(&[]), Err("bind_admission_refused_unread"));
            let mut facts = input(&[DRAW], 1, 0);
            let Yes(ref mut boundary) = facts.boundary else { unreachable!() };
            boundary.admission = &[];
            assert_eq!(prepare(facts).err(), Some("bind_admission_refused_unread"));
        }

        #[test]
        fn c2w_pba_room_probe_names_the_short_resource_and_records_nothing() {
            let cb = vk::CommandBuffer::from_raw(97);
            let plan = prepare(input(&[DRAW, SPLIT, DRAW_2], 2, 1)).unwrap().plan;
            assert_eq!(plan.probe_room(cb, SgprRoom { need: 1, free: 1 }), Err(super::Refusal::Unheld.name()));
            defer::claim([cb, vk::CommandBuffer::from_raw(98)]);
            assert!(defer::checkpoint(cb, 2));
            let (snap, image) = (defer::native_snapshot().unwrap(), defer::native_image().unwrap());
            assert_eq!(plan.probe_room(cb, SgprRoom { need: 64, free: 64 }), Ok(()));
            assert_eq!(plan.probe_room(cb, SgprRoom { need: 65, free: 64 }), Err("sgpr_room_short"));
            let huge = NativeBudget { ops: defer::RECYCLE_OPS, words: 0 };
            let events = [Event::Draw { ordinal: 23, budget: huge }];
            let big = prepare(input(&events, 1, 0)).unwrap().plan;
            assert_eq!(big.probe_room(cb, SgprRoom { need: 0, free: 0 }), Err("defer_room_short"));
            // Another buffer than the claimed batch list is not a batch with room.
            assert_eq!(plan.probe_room(vk::CommandBuffer::from_raw(98), SgprRoom { need: 0, free: 0 }),
                Err(super::Refusal::Unheld.name()));
            assert_eq!(defer::native_snapshot(), Some(snap));
            assert_eq!(defer::native_image(), Some(image));
            let _ = defer::release();
        }

        #[test]
        fn c2w_pba_close_resolves_handles_after_the_recheck_and_not_before() {
            use std::cell::RefCell;
            let plan = prepare(input(&[DRAW], 2, 1)).unwrap().plan;
            let window = PassWindow::open();
            // Draw time: the texture is view 7. Nothing resolves it: the plan holds register facts only.
            let texture = Cell::new(7);
            let order = RefCell::new(Vec::new());
            // The texture is buried and rebuilt in an earlier batch of the pass's interval.
            texture.set(9);
            let rendering = window.close(
                || { order.borrow_mut().push("recheck"); Ok(()) },
                |entry| plan.resolve(entry, |facts| {
                    order.borrow_mut().push("resolve");
                    assert_eq!(facts.key.base, 0x8000);
                    Ok(handles(texture.get(), 6))
                })).unwrap();
            assert_eq!(*order.borrow(), ["recheck", "resolve"]);
            let [Op::Barrier(_), Op::ClearDepth(image, ..), Op::Barrier(_), Op::Begin(begin)] =
                rendering.scopes[0].before.test_ops() else { panic!("expected a clear before the begin") };
            assert_eq!((begin.depth.image_view, *image), (vk::ImageView::from_raw(9), vk::Image::from_raw(6)));
            assert_eq!(begin.stencil.unwrap().image_view, vk::ImageView::from_raw(9));
            // A recheck that refuses never reaches the resolve.
            let refused = window.close(|| Err("backing_changed"), |entry| plan.resolve(entry, |_| panic!("resolved")));
            assert_eq!(refused.err(), Some("backing_changed"));
            // A null handle at the close refuses.
            assert_eq!(window.close(|| Ok(()), |entry| plan.resolve(entry, |_| Ok(handles(0, 6)))).err(), Some(ATTACHMENTS));
            assert_eq!(window.close(|| Ok(()), |entry| plan.resolve(entry, |_| Ok(handles(9, 0)))).err(), Some(ATTACHMENTS));
            drop(window);
        }

        #[cfg(debug_assertions)]
        #[test]
        #[should_panic(expected = "Vulkan handle taken before the pass close")]
        fn c2w_pba_a_handle_taken_in_the_window_before_the_close_asserts() {
            let _window = PassWindow::open();
            gate("view_try");
        }

        #[cfg(debug_assertions)]
        #[test]
        fn c2w_pba_the_gate_passes_outside_a_window_and_inside_the_close() {
            gate("plain part");
            let window = PassWindow::open();
            window.close(|| { gate("recheck"); Ok(()) }, |_| { gate("resolve"); Ok(()) }).unwrap();
            drop(window);
            gate("after the window");
        }

        #[cfg(debug_assertions)]
        #[test]
        #[should_panic(expected = "Vulkan handle taken before the pass close")]
        fn c2w_pba_the_gate_closes_again_after_the_close_returns() {
            let window = PassWindow::open();
            window.close(|| Ok(()), |_| { gate("resolve"); Ok(()) }).unwrap();
            gate("next draw");
        }

        #[test]
        fn c2w_pba_three_batch_interval_records_pass_ops_only_in_the_last_batch() {
            let batch = |n: u64| [vk::CommandBuffer::from_raw(200 + 2 * n), vk::CommandBuffer::from_raw(201 + 2 * n)];
            let device = defer::test_device();
            let plan = prepare(input(&[DRAW, SPLIT, DRAW_2], 2, 1)).unwrap().plan;
            let window = PassWindow::open();
            let mut ends = Vec::new();
            for n in 0..3 {
                let [cb, prologue] = batch(n);
                defer::claim([cb, prologue]);
                // The batch's own work: one boundary checkpoint (the only thing the interval records).
                assert!(defer::checkpoint(cb, n));
                if n < 2 {
                    // Not the close: no pass ops. Another batch's list has no claim here.
                    assert_eq!(plan.probe_room(batch(n + 1)[0], SgprRoom { need: 0, free: 0 }), Err(super::Refusal::Unheld.name()));
                } else {
                    let rendering = window.close(|| Ok(()), |entry| plan.resolve(entry, |_| Ok(handles(5, 6)))).unwrap();
                    assert_eq!(rendering.budget, plan.budget());
                    let held = rendering.hold_spot(rendering.reserve_spot(cb).unwrap()).unwrap();
                    let finished = held.record_spot_draws(|cb, ordinal, _| {
                        unsafe { device.cmd_draw_indexed(cb, 3, 1, 0, 0, ordinal as u32); }
                        DrawPos { batch: 3, uses: ordinal }
                    });
                    let done = finished.finish_spot(|cb, _| {
                        let all = vk::PipelineStageFlags::ALL_COMMANDS;
                        let memory = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
                        unsafe {
                            device.cmd_end_rendering(cb);
                            device.cmd_pipeline_barrier(cb, all, all, vk::DependencyFlags::empty(), &[memory], &[], &[]);
                        }
                        Ok(())
                    }).unwrap();
                    done.publish_spot(|_| Ok(())).unwrap();
                }
                let snap = defer::native_snapshot().unwrap();
                ends.push((snap.ops_len, snap.words_len));
                let _ = defer::release();
            }
            let budget = plan.budget();
            assert_eq!(ends[0].0, 1);
            assert_eq!(ends[1], ends[0]);
            assert_eq!((ends[2].0 - ends[0].0, ends[2].1 - ends[0].1), (budget.ops, budget.words));
        }

        #[test]
        fn c2w_spot_reserves_the_exact_suffix_and_rolls_it_back_until_publish() {
            let [cb, prologue] = [vk::CommandBuffer::from_raw(93), vk::CommandBuffer::from_raw(94)];
            let plan = rendered(input(&[DRAW, SPLIT, DRAW_2], 2, 1)).0;
            assert!(plan.reserve_spot(cb).is_err());
            defer::claim([cb, prologue]);
            let device = defer::test_device();
            let reserve = || plan.reserve_spot(cb).unwrap();
            let _ = reserve();
            assert!(defer::checkpoint(cb, 8));
            let stale = reserve();
            assert!(defer::checkpoint(cb, 9));
            assert!(plan.hold_spot(stale).is_err());
            let room = reserve();
            let short = NativeBudget { words: plan.budget.words - 1, ..plan.budget };
            assert_eq!(room.hold_pass(short).err(), Some(defer::RoomError::Short));
            let before = defer::native_snapshot().unwrap();
            let origin = defer::native_image().unwrap();
            drop(plan.hold_spot(reserve()).unwrap());
            assert_eq!(defer::native_snapshot(), Some(before));
            assert_eq!(defer::native_image(), Some(origin.clone()));
            let draw = |cb: vk::CommandBuffer, ordinal: u64, cold: bool| {
                assert!(cold);
                unsafe { device.cmd_draw_indexed(cb, 3, 1, 0, 0, ordinal as u32); }
                DrawPos { batch: 8, uses: 100 + ordinal }
            };
            let close_with = |cb, memory| {
                let all = vk::PipelineStageFlags::ALL_COMMANDS;
                unsafe {
                    device.cmd_end_rendering(cb);
                    device.cmd_pipeline_barrier(cb, all, all, vk::DependencyFlags::empty(), &[memory], &[], &[]);
                }
                Ok(LAST)
            };
            let close = |cb, suffix: &SpotSuffix| {
                // The recording itself says where the last draw is and which view the last Begin has.
                assert_eq!((suffix.last_ordinal, suffix.last_draw), (25, DrawPos { batch: 8, uses: 125 }));
                let begin = suffix.facts.begin.unwrap();
                assert_eq!((begin.view, begin.layout), (vk::ImageView::from_raw(5), vk::ImageLayout::GENERAL));
                assert_eq!(suffix.facts.last_draw_op, Some(8));
                close_with(cb, vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                    .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE))
            };
            let record = || plan.hold_spot(reserve()).unwrap().record_spot_draws(draw);
            // Each refusal at the close leaves the batch list byte-equal at its origin.
            assert_eq!(record().finish_spot::<()>(|_, _| Err("finish refused")).err(), Some("finish refused"));
            assert_eq!(defer::native_snapshot(), Some(before));
            assert_eq!(defer::native_image(), Some(origin.clone()));
            assert_eq!(record().finish_spot(|_, _| Ok(())).err(), Some("handback_commit_unproved"));
            assert_eq!(defer::native_snapshot(), Some(before));
            assert_eq!(defer::native_image(), Some(origin.clone()));
            assert_eq!(record().finish_spot(|cb, _| close_with(cb, vk::MemoryBarrier::default())).err(),
                Some("handback_commit_unproved"));
            assert_eq!(defer::native_snapshot(), Some(before));
            assert_eq!(defer::native_image(), Some(origin.clone()));
            let refused = record().finish_spot(close).unwrap().publish_spot(|_| Err("publish refused"));
            assert_eq!(refused, Err("publish refused"));
            assert_eq!(defer::native_snapshot(), Some(before));
            assert_eq!(defer::native_image(), Some(origin.clone()));
            assert_eq!(record().finish_spot(close).unwrap().publish_spot(|last| {
                assert_eq!(*last, LAST);
                Ok(())
            }), Ok(LAST));
            let after = defer::native_snapshot().unwrap();
            assert_eq!((after.ops_len - before.ops_len, after.words_len - before.words_len), (plan.budget.ops, plan.budget.words));
            assert_eq!((after.ops_cap, after.words_cap), (before.ops_cap, before.words_cap));
            let _ = defer::release();
        }
    }
}

/// Append a stage's block to the part's SGPR words. A uniform block starts on the ring's uniform alignment (the upload's
/// base is one too) and takes whole uvec4s; a push block follows the last. Returns the block's first word and its words.
fn pack_stage<'a>(packed: &'a mut Vec<u32>, stage: &lowering::LoweredStage, words: &[u32], ubo_align: u32)
    -> Result<(u32, &'a mut [u32]), Refusal>
{
    let first = stage.block_start(packed.len(), ubo_align);
    let end = first.checked_add(words.len()).filter(|&end| end <= ring::RING_BYTES / 4)
        .ok_or(Refusal::SgprRoomShort)?;
    let padded = first.checked_add(stage.block_words().max(words.len())).filter(|&end| end <= ring::RING_BYTES / 4)
        .ok_or(Refusal::SgprRoomShort)?;
    packed.resize(first, 0);
    packed.extend_from_slice(words);
    packed.resize(padded, 0);
    Ok((first as u32, &mut packed[first..end]))
}

fn draw_source(packets: &span::PacketSeal, ordinal: usize, at: u64) -> Result<(u32, u32), Refusal> {
    at.checked_add(8).ok_or(Refusal::DrawLocationUnread)?;
    let words = packets.member_payload(ordinal, at).ok_or(Refusal::DrawLocationUnread)?;
    if words[2] != 0 || words[3] != 0 { return Err(Refusal::DrawInitiatorUnsupported); }
    Ok((words[0], words[1]))
}

fn selected_use(mask: u32, packed: u32, fallback: u32) -> Result<Option<bool>, Refusal> {
    let selected = part::instance_location(packed, fallback);
    let selected_use = lowering::uses_base_word(mask, selected);
    if selected != fallback && selected_use != lowering::uses_base_word(mask, fallback) {
        return Err(Refusal::InstanceSlotReadDiffers);
    }
    Ok(selected_use)
}

/// The index width in bytes and its Vulkan type, from the sealed run's width in BITS (16 or 32). Any other width refuses
/// `IndexBounds`: it is never read as bytes and never defaulted to 4. (The slot lowering's `Index.width` is already in
/// bytes, 2 or 4, and refuses any other stride by its own name.)
fn index_width_bits(bits: u32) -> Result<(u64, vk::IndexType), Refusal> {
    match bits {
        16 => Ok((2, vk::IndexType::UINT16)),
        32 => Ok((4, vk::IndexType::UINT32)),
        _ => Err(Refusal::IndexBounds),
    }
}

fn index_range((base, count, width): (u64, u32, u32), words: DrawWords) -> Result<(), Refusal> {
    let (indices, _, first, _, _) = words.expanded();
    if !matches!(width, 16 | 32) { return Err(Refusal::IndexBounds); }
    let bytes = u64::from(width / 8);
    if count == 0 || base % bytes != 0 || !crate::gpu::cp::valid(base, u64::from(count) * bytes)
        || first.checked_add(indices).is_none_or(|end| end > count)
    { return Err(Refusal::IndexBounds); }
    Ok(())
}

fn check_program(
    stamp: Option<store_client::ProgramStamp>, header: PacketHeader, stage: &lowering::LoweredStage,
    pixel_control: Option<u32>, witness: &mut dyn FnMut(Space, u32, u32) -> bool,
) -> Result<(), Refusal> {
    let stamp = stamp.ok_or(Refusal::HeaderChanged)?;
    if pixel_control.is_some_and(|word| stamp.ctx.first() != Some(&(0x203, word))) {
        return Err(Refusal::ShaderControl);
    }
    let rsrc2 = stamp.sh[2].1;
    let count = ((rsrc2 >> 1) & 31) | ((rsrc2 >> 22) & 32);
    if count != u32::from(stage.user_count) || header.user_end() != Some(stage.user_count) { return Err(Refusal::ProgramInterface); }
    for (index, word) in stamp.sh {
        if !witness(Sh, index, word) { return Err(Refusal::ForeignShader); }
    }
    for &(index, word) in &stamp.ctx[..stamp.ctx_len] {
        if !witness(Ctx, index, word) { return Err(Refusal::ShaderControl); }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn resolve(
    exec: &Exec, walk: &PlacementWalk, resource: &lowering::LoweredResource, spec: &rdna::translate::ResSpec,
    raw: &[u32], answers: &mut Vec<Placement>, reads: &mut Vec<(u64, u64)>,
    sampled: &mut Vec<vk::Image>, stencil: &mut Vec<vk::Image>,
) -> Result<(Descriptor, [u32; INFO_DWORDS]), Refusal> {
    use crate::gpu::{desc::{Tsharp, Vsharp}, images};
    use rdna::translate::{ImageDim, ResSpec};
    spot::gate("resolve");
    let slot = resource.binding;
    match (resource.kind, spec, raw) {
        (lowering::Kind::Buffer, ResSpec::Buffer { format, dst_sel }, [_, _, _, _]) => {
            let v = Vsharp::decode(raw);
            if (v.format, v.dst_sel) != (*format, *dst_sel) { return Err(Refusal::ProgramInterface); }
            let size = v.byte_size().filter(|&n| n > 0 && n <= u64::from(u32::MAX)).ok_or(Refusal::BindUnknown)?;
            if !crate::gpu::cp::valid(v.base, size) { return Err(Refusal::BindUnknown); }
            let place = exec.place_try(walk, PlacementKind::Vertex { slot: None, written: false, sized: true }, v.base, size)
                .map_err(|_| Refusal::BindUnknown)?;
            let (buffer, offset, available) = place.binding;
            let ctx = crate::gpu::vk::try_ctx().ok_or(Refusal::BindUnknown)?;
            let align = ctx.limits.min_storage_buffer_offset_alignment.max(4);
            let bias = offset % align;
            let range = (bias + size).next_multiple_of(4);
            if buffer == vk::Buffer::null() || range > bias + available || range > u64::from(ctx.limits.max_storage_buffer_range) {
                return Err(Refusal::BindUnknown);
            }
            answers.push(place);
            reads.push((v.base, size));
            let descriptor = vk::DescriptorBufferInfo { buffer, offset: offset - bias, range };
            Ok((Descriptor::Buffer(slot, descriptor), [bias as u32, v.stride, size as u32, v.index_limit()]))
        }
        (lowering::Kind::Image, ResSpec::Image { dim, class, .. }, [_, _, _, _, _, _, _, _]) => {
            let t = Tsharp::decode(raw);
            if ImageDim::from_type(t.ty, t.depth) != Some(*dim) { return Err(Refusal::BindUnknown); }
            let (view, image) = images::view_try(&t, crate::gpu::frame_now(), false)
                .ok().flatten().filter(|&(v, i)| v != vk::ImageView::null() && i != vk::Image::null()).ok_or(Refusal::BindUnknown)?;
            sampled.push(image);
            if images::vk_format(t.format) == Some(vk::Format::R8_UINT) { stencil.push(image); }
            // A class-agnostic image (`NumClass::Any`) is read through the variable of the T#'s class: the info word names it.
            let mut info = [0; INFO_DWORDS];
            if *class == rdna::translate::NumClass::Any {
                info[rdna::translate::IMAGE_CLASS_INFO as usize] = crate::gpu::native_frame::compute::num_class(t.format).code();
            }
            Ok((Descriptor::Image(slot, ResolvedView { handle: view, layout: vk::ImageLayout::GENERAL }), info))
        }
        (lowering::Kind::Sampler { compare }, ResSpec::Sampler, [a, b, c, d]) => {
            let sampler = images::sampler_try([*a, *b, *c, *d], compare).ok().flatten()
                .filter(|&sampler| sampler != vk::Sampler::null()).ok_or(Refusal::BindUnknown)?;
            Ok((Descriptor::Sampler(slot, sampler), [0; INFO_DWORDS]))
        }
        _ => Err(Refusal::ProgramInterface),
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::hle::libs::agc_cmd::op::DRAW_INDEX_INDIRECT;

    fn draw(location: u32, initiator: u32) -> [u32; 5] {
        [crate::hle::libs::agc::pm4_hdr(DRAW_INDEX_INDIRECT, 4, false), 0, location, 0, initiator]
    }

    #[test]
    fn a_sealed_index_width_in_bits_is_two_or_four_bytes_and_nothing_else() {
        assert_eq!(index_width_bits(16), Ok((2, vk::IndexType::UINT16)));
        assert_eq!(index_width_bits(32), Ok((4, vk::IndexType::UINT32)));
        // Bytes read as bits, or any other width, is refused (the old code made 2 a size of 0 and 8 a 1 byte UINT32).
        for bits in [0, 1, 2, 4, 8, 24, 64] {
            assert_eq!(index_width_bits(bits), Err(Refusal::IndexBounds), "{bits}");
        }
    }

    #[test]
    fn c2w_40_reuse_checks_handle_area_generation_and_clear_effect() {
        use ash::vk::Handle;
        let recorder = PartRecorder::new(Default::default());
        let proof = RenderingIdentity {
            bind_serial: 1, range_record: vec![(1, 0x1000..0x2000)],
            depth: Attachment {
                image: vk::Image::from_raw(2), view: vk::ImageView::from_raw(3), backing_generation: 4,
                format: vk::Format::D32_SFLOAT, swizzle: 24, aspects: vk::ImageAspectFlags::DEPTH,
                mips: 0..1, slices: 0..1, layout: vk::ImageLayout::GENERAL,
                load: vk::AttachmentLoadOp::CLEAR, store: vk::AttachmentStoreOp::STORE, clear: [0, 0],
            },
            stencil: None,
            area: vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: 32, height: 32 } },
            layers: 1, samples: vk::SampleCountFlags::TYPE_1, flags: vk::RenderingFlags::empty(),
            view_mask: 0, hazard_serial: 5, effect_serial: 6,
        };
        let facts = || Transition { outside: Vec::new(), inside: Vec::new(), order_proven: true,
            pending_alias: false, clear_substitution: false, resolve_absent: true, load_clear_applied: false };
        let before = proof.plan(None, facts(), &recorder).unwrap().planned();
        assert_eq!((before.begins, before.clears), (1, 1));
        let applied = || Transition { load_clear_applied: true, ..facts() };
        let reuse = proof.plan(Some(&proof), applied(), &recorder).unwrap().planned();
        assert_eq!((reuse.reused, reuse.budget.ops, reuse.clears), (true, 0, 0));
        assert!(matches!(proof.plan(None, applied(), &recorder), Err(Refusal::ClearPending)));
        let mut load = proof.clone();
        load.depth.load = vk::AttachmentLoadOp::LOAD;
        for next in [
            RenderingIdentity { depth: Attachment { image: vk::Image::from_raw(9),
                view: vk::ImageView::from_raw(10), ..load.depth.clone() }, ..load.clone() },
            RenderingIdentity { area: vk::Rect2D { offset: vk::Offset2D { x: 1, y: 0 }, ..load.area }, ..load.clone() },
            RenderingIdentity { depth: Attachment { backing_generation: 7, ..load.depth.clone() }, ..load.clone() },
        ] {
            let planned = next.plan(Some(&load), facts(), &recorder).unwrap().planned();
            assert_eq!((planned.reused, planned.begins, planned.budget.ops), (false, 1, 2));
        }
        assert!(matches!(load.plan(Some(&load), Transition { pending_alias: true, ..facts() }, &recorder),
            Err(Refusal::ClearPending)));
    }

    #[test]
    fn c2w_40_draw_suffix_reprices_an_absolute_cold_cut() {
        let budget = |ops, words| defer::NativeBudget { ops, words };
        let mut room = DrawRoom::default();
        let prices = [
            RunBudget { cold: budget(32, 19), changed: budget(32, 19) },
            RunBudget { cold: budget(32, 21), changed: budget(6, 18) },
        ];
        room.price([5, 7].into_iter(), 8, &prices).unwrap();
        assert_eq!(room.at(5, None), Ok((budget(33, 19), budget(41, 37))));
        assert_eq!(room.at(6, Some(0)), Ok((budget(1, 0), budget(8, 18))));
        assert_eq!(room.at(7, Some(0)), Ok((budget(7, 18), budget(7, 18))));
        assert_eq!(room.at(7, None), Ok((budget(33, 21), budget(33, 21))));
        assert_eq!(room.at(8, None), Err(Refusal::PartMoved));
    }

    fn block_stage(iface: lowering::SgprIface, dwords: u16) -> lowering::LoweredStage {
        lowering::LoweredStage {
            code_hash: 1, dwords, iface, sgpr_binding: 0, user_count: 0, user_mask: 0, words: Box::default(), pointers: Box::default(),
            resources: Box::default(), descriptors: 1, write_slots: Some(0), bound_slots: Some(0), base_instance: None,
            stores: None, sgpr_words: Box::default(), reads: 0,
        }
    }

    #[test]
    fn c2w_39_packed_stages_keep_run_order_and_resolved_words() {
        let push = |dwords| block_stage(lowering::SgprIface::Push { pc: 0 }, dwords);
        let mut packed = Vec::new();
        let (vs0, words) = pack_stage(&mut packed, &push(5), &[0, 0, 0, 0, 5], 64).unwrap();
        words[..INFO_DWORDS].copy_from_slice(&[1, 2, 3, 4]);
        // The first run has no PS.
        let (vs1, _) = pack_stage(&mut packed, &push(2), &[6, 7], 64).unwrap();
        let (ps1, words) = pack_stage(&mut packed, &push(4), &[0; INFO_DWORDS], 64).unwrap();
        words.copy_from_slice(&[8, 9, 10, 11]);
        assert_eq!((vs0, vs1, ps1), (0, 5, 7));
        assert_eq!(packed, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);

        let cap = ring::RING_BYTES / 4;
        packed.resize(cap - 1, 0);
        assert!(matches!(pack_stage(&mut packed, &push(2), &[12, 13], 64), Err(Refusal::SgprRoomShort)));
        assert_eq!(packed.len(), cap - 1);
        assert_eq!(pack_stage(&mut packed, &push(1), &[12], 64).unwrap().0 as usize, cap - 1);
    }

    #[test]
    fn a_uniform_block_starts_on_the_ubo_alignment_and_takes_whole_uvec4s() {
        let uniform = |dwords| block_stage(lowering::SgprIface::Uniform, dwords);
        let mut packed = vec![9; 5];
        // 64 bytes of alignment is 16 words; the block of 6 dwords is padded to 8.
        let (base, words) = pack_stage(&mut packed, &uniform(6), &[1; 6], 64).unwrap();
        assert_eq!((base, words.len()), (16, 6));
        assert_eq!(packed.len(), 16 + 8);
        assert_eq!(&packed[5..16], &[0; 11]);
        let cap = ring::RING_BYTES / 4;
        packed.resize(cap - 4, 0);
        assert!(matches!(pack_stage(&mut packed, &uniform(6), &[1; 6], 64), Err(Refusal::SgprRoomShort)));
        assert_eq!(packed.len(), cap - 4);
    }

    #[test]
    fn c2w_38_each_draw_supplies_its_own_location_and_sh_action() {
        let a = draw(0x0091_0090, 0);
        let b = draw(0x0000_0092, 0);
        let words = [a, b].concat();
        let seal = span::PacketSeal::new((1, 2, 3), 0x1000, 0x1028, words).unwrap();
        let member = ShMember { record: [8, 9, 0, u32::MAX - 7, 23],
            rec_addr: 0, index: (0, 8, 16), inst_loc: 0x93 };
        let decide = |packed| part::sh_decide_at(&ShGlobals::default(), ProgramFacts::UNKNOWN, &member, packed);
        let first = draw_source(&seal, 0, 0x1000).unwrap().1;
        let second = draw_source(&seal, 1, 0x1014).unwrap().1;
        assert_eq!(decide(first), Ok([Some((0x90, u32::MAX - 7)), Some((0x91, 23))]));
        assert_eq!(decide(second), Ok([Some((0x92, u32::MAX - 7)), Some((0x93, 23))]));
        assert_eq!(decide(0), Ok([None, Some((0x93, 23))]));
        assert_eq!(part::sh_decide_at(&ShGlobals::default(), ProgramFacts::UNKNOWN,
            &ShMember { inst_loc: 0, ..member }, 0), Ok([None; 2]));
        assert_eq!(decide(0x1234), Err(ShStop::Unknown));
        assert_eq!(draw_source(&seal, 1, 0x1000), Err(Refusal::DrawLocationUnread));
        assert_eq!(draw_source(&seal, 2, 0x1028), Err(Refusal::DrawLocationUnread));
        assert_eq!(selected_use(1 << (0x91 - part::GS_USER_DATA), first, 0x93), Err(Refusal::InstanceSlotReadDiffers));
        assert_eq!(selected_use(0, first, 0x93), Ok(Some(false)));
        assert_eq!(member.record[3] as i32, -8);
    }

    #[test]
    fn c2w_38_checked_fetch_distinguishes_missing_zero_and_changed_high_half() {
        let before = draw(0x0091_0090, 0);
        let after = draw(0x0092_0090, 0);
        let witness = |words: &[u32; 5], len| {
            let fetch = span::Fetch { header: words[0], len, payload: &|i| words[1 + i as usize] };
            fetch.draw_location()
        };
        assert_eq!(check_location(None, || Some(0)), Err(Refusal::DrawLocationUnread));
        assert_eq!(check_location(Some(0), || witness(&draw(0, 0), 3)), Err(Refusal::DrawLocationUnread));
        assert_eq!(check_location(Some(0), || witness(&draw(0, 0), 4)), Ok(()));
        assert_eq!(check_location(Some(before[2]), || witness(&before, 4)), Ok(()));
        assert_eq!(check_location(Some(before[2]), || witness(&after, 4)), Err(Refusal::DrawLocationDiffers));
        let opaque = span::PacketSeal::new((1, 2, 3), 0x1000, 0x1014, draw(0, 0x20).into()).unwrap();
        assert_eq!(draw_source(&opaque, 0, 0x1000), Err(Refusal::DrawInitiatorUnsupported));
    }
}
