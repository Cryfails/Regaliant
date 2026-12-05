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
        let ctx = crate::gpu::vk::try_ctx().ok_or(Refusal::ProgramInterface)?;
        let device = ctx.direct.as_ref().ok_or(Refusal::ProgramInterface)?;
        let store = device.store.as_ref().ok_or(Refusal::StoreMiss)?;
        let plan = self.plan.as_ref().ok_or(Refusal::ProgramInterface)?;
        if runs.len() != states.len() || runs.len() != plan.inputs.len() { return Err(Refusal::ProgramInterface); }
        let walk = exec.begin_place_try(PlaceConfig::read()).map_err(|_| Refusal::BindUnknown)?;
        self.reads.extend(plan.words.reads.ranges().map(|(at, bytes)| (at, bytes.len() as u64)));
        for (run_id, (run, state)) in runs.iter().zip(states).enumerate() {
            let Ok(PendingState::Checked(state)) = state else { return Err(Refusal::ProgramInterface); };
            let handle = self.handles[run_id];
            let objects = store_client::objects(handle).ok_or(Refusal::StoreMiss)?;
            let input = &plan.inputs[run_id];
            let (spec, pixel_spec, layout) = store.binding_layout(handle).ok_or(Refusal::StoreMiss)?;
            let [range] = objects.interface().push_ranges else { return Err(Refusal::ProgramInterface); };
            if range.offset != 0 || range.size != 8 || ctx.limits.max_push_constants_size < 8
                || range.stage_flags != (vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
            { return Err(Refusal::ProgramInterface); }
            if !objects.push || !objects.sgpr_pc || objects.set_layout == vk::DescriptorSetLayout::null()
                || objects.pipeline_layout == vk::PipelineLayout::null() || objects.shaders.geometry != vk::ShaderEXT::null()
                || (objects.shaders.fragment != vk::ShaderEXT::null()) != input.lowered.pixel.is_some()
            { return Err(Refusal::ProgramInterface); }
            state.state.validate(device.capabilities, objects.shaders).map_err(|_| Refusal::ProgramInterface)?;
            let (base, count, width) = sealed(run.index)?;
            let size = u64::from(count) * u64::from(width / 8);
            let answer = exec.place_try(&walk, PlacementKind::Index, base, size).map_err(|_| Refusal::BindUnknown)?;
            let (buffer, offset, range) = answer.binding;
            if buffer == vk::Buffer::null() || offset % u64::from(width / 8) != 0 || range < size {
                return Err(Refusal::IndexBounds);
            }
            self.answers.push(answer);
            self.reads.push((base, size));
            let index = IndexBinding { buffer, offset, format: if width == 16 { vk::IndexType::UINT16 } else { vk::IndexType::UINT32 } };
            let mut descriptors = Descriptors::new();
            let mut bases = [0; 2];
            for (i, stage) in [Some(&input.lowered.vertex), input.lowered.pixel.as_ref().map(|(stage, _)| stage)].into_iter().enumerate() {
                let Some(stage) = stage else { continue; };
                let spec = if i == 0 { spec } else { pixel_spec.ok_or(Refusal::ProgramInterface)? };
                if usize::from(stage.sgpr_pc) != i * 4 || usize::from(stage.descriptors) != 1 + stage.resources.len() {
                    return Err(Refusal::ProgramInterface);
                }
                let stages = if i == 0 { vk::ShaderStageFlags::VERTEX } else { vk::ShaderStageFlags::FRAGMENT };
                let put = |descriptors: &mut Descriptors, descriptor: Descriptor| {
                    let kind = match descriptor {
                        Descriptor::Sgpr(_) | Descriptor::Buffer(..) => vk::DescriptorType::STORAGE_BUFFER,
                        Descriptor::Image(..) => vk::DescriptorType::SAMPLED_IMAGE,
                        Descriptor::Sampler(..) => vk::DescriptorType::SAMPLER,
                    };
                    if !layout.iter().any(|b| b.slot == descriptor.binding() && b.kind == kind.as_raw() as u32
                        && b.count == 1 && b.stages == stages.as_raw())
                    { return Err(Refusal::ProgramInterface); }
                    descriptors.push(descriptor, ctx.max_push as usize).map_err(|_| Refusal::ProgramInterface)
                };
                put(&mut descriptors, Descriptor::Sgpr(stage.sgpr_binding))?;
                let words = plan.words.sgpr(run_id, i == 1).ok_or(Refusal::ProgramInterface)?;
                let (base, stage_words) = pack_stage(&mut self.sgpr, words)?;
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
                PreparedRun::new(objects.shaders, objects.pipeline_layout, descriptors, bases, index)));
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

fn pack_stage<'a>(packed: &'a mut Vec<u32>, words: &[u32]) -> Result<(u32, &'a mut [u32]), Refusal> {
    let first = packed.len();
    let end = first.checked_add(words.len()).filter(|&end| end <= ring::RING_BYTES / 4)
        .ok_or(Refusal::SgprRoomShort)?;
    packed.extend_from_slice(words);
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
        (lowering::Kind::Image, ResSpec::Image { dim, .. }, [_, _, _, _, _, _, _, _]) => {
            let t = Tsharp::decode(raw);
            if ImageDim::from_type(t.ty, t.depth) != Some(*dim) { return Err(Refusal::BindUnknown); }
            let (view, image) = images::view_try(&t, crate::gpu::frame_now(), false)
                .ok().flatten().filter(|&(v, i)| v != vk::ImageView::null() && i != vk::Image::null()).ok_or(Refusal::BindUnknown)?;
            sampled.push(image);
            if images::vk_format(t.format) == Some(vk::Format::R8_UINT) { stencil.push(image); }
            Ok((Descriptor::Image(slot, ResolvedView { handle: view, layout: vk::ImageLayout::GENERAL }), [0; INFO_DWORDS]))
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

    #[test]
    fn c2w_39_packed_stages_keep_run_order_and_resolved_words() {
        let mut packed = Vec::new();
        let (vs0, words) = pack_stage(&mut packed, &[0, 0, 0, 0, 5]).unwrap();
        words[..INFO_DWORDS].copy_from_slice(&[1, 2, 3, 4]);
        // The first run has no PS.
        let (vs1, _) = pack_stage(&mut packed, &[6, 7]).unwrap();
        let (ps1, words) = pack_stage(&mut packed, &[0; INFO_DWORDS]).unwrap();
        words.copy_from_slice(&[8, 9, 10, 11]);
        assert_eq!((vs0, vs1, ps1), (0, 5, 7));
        assert_eq!(packed, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);

        let cap = ring::RING_BYTES / 4;
        packed.resize(cap - 1, 0);
        assert!(matches!(pack_stage(&mut packed, &[12, 13]), Err(Refusal::SgprRoomShort)));
        assert_eq!(packed.len(), cap - 1);
        assert_eq!(pack_stage(&mut packed, &[12]).unwrap().0 as usize, cap - 1);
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
