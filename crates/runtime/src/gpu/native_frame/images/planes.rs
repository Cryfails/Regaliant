use crate::gpu::native_frame::images::*;
use crate::gpu::native_frame::resource::{self as history, BindingProof, Coverage, DepthRoute, Operation, RecordedWrite, Region, Store, WriteDeclaration};
use ash::vk::Handle as _;
use super::target_spec::target_fill_placement;
use super::super::issue::allwhy::what_if::{Outcome, wifimg as wi, wifdraw::{DrawRule, Visit}};
use rdna::seal::{Evaluation, EvaluationPolicy, Off as SealOff};

const IMPORT_PREFLIGHT: DrawRule = DrawRule::new("draw.depth.import_plane_preflight", "-", "AMD DB fields, AddrLib and Vulkan Depth/Stencil Aspect Copy");

/// One issued image initialization. Stores partition its destination into the
/// backing pieces that can each receive a receipt.
pub(in crate::gpu::native_frame::images) struct ImageInitialization {
    pub reach: Region,
    pub backing: Vec<history::Backing>,
    pub stores: Vec<Store>,
}

pub(in crate::gpu::native_frame::images) fn backing_bytes(backing: history::Backing) -> GuestRange {
    match backing.storage {
        history::Storage::Direct(run) => GuestRange { base: run.guest, len: run.backing.len },
        history::Storage::Owned { bytes, .. } => bytes,
    }
}

pub(in crate::gpu::native_frame::images) fn record_image_initializations(
    io: &mut Io<'_>, op: Operation, jobs: &[ImageInitialization], out: &mut Vec<RecordedWrite>,
    issue: impl FnOnce(&mut Io<'_>, vk::CommandBuffer) -> Result<(), &'static str>,
) -> Result<(), &'static str> {
    if jobs.is_empty() {
        return Err("resource_transfer_not_recorded");
    }
    let cb = io.rec.cmd();
    if cb == vk::CommandBuffer::null() || io.rec.recording() != op.recording
        || io.rec.write_claims()?.operation(op.at, op.ordinal)? != op
    {
        return Err("resource_transfer_recording_changed");
    }
    let mut claims = Vec::with_capacity(jobs.len());
    let start = out.len();
    let mut issuing = false;
    let result = (|| {
        for (index, job) in jobs.iter().enumerate() {
            let declaration = WriteDeclaration {
                op, output: u32::try_from(index).map_err(|_| "resource_transfer_count")?,
                usage: Use::TransferDst, reach: job.reach, load: Coverage::None, overwrite: Coverage::Whole,
            };
            declaration.validate()?;
            let recorder = io.rec.write_claims()?;
            let claim = recorder.declare(declaration, &BindingProof::Prepared(op))?;
            claims.push(claim);
            recorder.reserve(claim, cb, &job.backing)?;
        }
        issuing = true;
        issue(io, cb)?;
        if let Some(why) = io.rec.failed() {
            return Err(why);
        }
        if io.rec.cmd() != cb || io.rec.recording() != op.recording {
            return Err("resource_transfer_recording_changed");
        }
        for (job, &claim) in jobs.iter().zip(&claims) {
            let first = out.len();
            let recorder = io.rec.write_claims()?;
            recorder.recorded(claim, cb, &job.stores, out)?;
            if out.len() != first + job.stores.len() || out[first..].iter().any(|write| write.claim() != claim) {
                return Err("resource_transfer_not_recorded");
            }
        }
        Ok(())
    })();
    if result.is_err() {
        out.truncate(start);
        // A failed issue can have touched some destinations. Keep those
        // reservations visible to the recorder's command failure handling.
        if !issuing && let Ok(recorder) = io.rec.write_claims() {
            for claim in claims {
                let _ = recorder.cancel(claim);
            }
        }
    }
    result
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RestoreLayer {
    Sample,
    Copy,
    Clear(u32),
}

#[derive(Debug)]
struct RestoreRun {
    first: u32,
    count: u32,
    action: RestoreLayer,
}

/// A complete mip and layer window from one logical image. Every source
/// piece is checked before any GPU work. A ready view needs no GPU commands.
#[derive(Debug)]
pub(in crate::gpu::native_frame) struct DepthArrayRestore {
    source: Surface,
    target: Surface,
    plane: DsPlane,
    level: u32,
    extent: vk::Extent3D,
    runs: Vec<RestoreRun>,
    inputs: Vec<(history::Region, history::VersionId)>,
    outputs: Vec<history::Region>,
}

impl DepthArrayRestore {
    /// The caller supplies H's current source backing and J's ordered access.
    /// Plan after waits and before recording into the reserved destination.
    /// The registered logical identity must come from A's lifetime proof.
    pub(in crate::gpu::native_frame) fn plan(
        versions: &dyn history::ResourceHistory, source: history::Region, backing: &[history::Backing],
        target: history::Region, access: history::Access, unrestricted: bool, graphics: bool,
    ) -> Result<Self, &'static str> {
        use history::{Blocker, Evidence, Resource};
        let bad = name::TARGET_DEPTH_LAYOUT_CHANGED;
        let Resource::Image { id, surface, span } = source.resource else { return Err(bad) };
        let Resource::Image { id: target_id, surface: dst, span: dst_span } = target.resource else { return Err(bad) };
        let plane = DsPlane::of_aspect(dst.aspect).ok_or(bad)?;
        let bound = if surface.image == dst.image {
            // Growth removes the old image from the active table before
            // creating the destination. Its retained view still identifies
            // the exact source, subject to the current per-layer evidence.
            versions.retained_identity(dst)?
        } else {
            versions.identity(dst)?
        };
        if bound != target_id || (span.lo, span.first, span.count) != (dst_span.lo, dst_span.first, dst_span.count) {
            return Err(bad);
        }
        let from = versions.layout(id, surface.aspect)?;
        let to = versions.layout(target_id, dst.aspect)?;
        check_restore_window(from, source, span)?;
        check_restore_window(to, target, dst_span)?;
        if surface.image != dst.image && (to.samples != 1 || !graphics) {
            return Err(if to.samples != 1 { name::IMAGE_MSAA_COPY } else { depthcopy::QUEUE });
        }
        let mip = &to.layout.mips[span.lo as usize];
        let extent = vk::Extent3D { width: mip.texel_w, height: mip.texel_h, depth: 1 };
        let mut plan = Self { source: surface, target: dst, plane, level: span.lo, extent, runs: Vec::new(), inputs: Vec::new(), outputs: Vec::new() };
        for layer in layer_span((span.first, span.count)) {
            let src_cell = restore_cell(source, from, layer).ok_or(bad)?;
            let dst_cell = restore_cell(target, to, layer).ok_or(bad)?;
            let mut action = None;
            let start = plan.inputs.len();
            versions.inspect(src_cell, backing, access, &mut |piece, evidence| {
                let version = match evidence {
                    Evidence::Version(version) => version,
                    Evidence::Missing(why) => return Err(why),
                    Evidence::Blocked(Blocker::Skipped { why, .. }) => return Err(why),
                    Evidence::Blocked(Blocker::Possible(store)) => return Err(store.why),
                };
                let Resource::Image { id: owner, surface: held, span: held_span } = version.region.resource else {
                    return Err(plane.storage_error());
                };
                // Inspect also finds physical aliases. Only versions of this
                // source plane can prove its pixels, even when layouts match.
                if owner != id || held.image != surface.image || held.aspect != surface.aspect || held.format != surface.format
                    || held_span.lo != span.lo || held_span.hi != span.lo || !layer_span((held_span.first, held_span.count)).contains(&layer)
                    || piece.resource != src_cell.resource || piece.rect != src_cell.rect || piece.z != src_cell.z
                    || piece.samples != src_cell.samples
                {
                    return Err(plane.storage_error());
                }
                let route = depth_layout::select_depth_route(src_cell, version.content, version.origin.is_some(), from,
                    to, dst_cell, access, unrestricted, graphics, plane_msaa::PlaneMsaaOffer::NONE)?;
                let next = match route {
                    DepthRoute::Sample => RestoreLayer::Sample,
                    DepthRoute::Copy => RestoreLayer::Copy,
                    DepthRoute::Render => RestoreLayer::Clear(depth_restore::import_clear(to.format, plane, from.format, version.content)
                        .ok_or(IMAGE_REFILL_DEPTH_RANGE)?),
                };
                if action.is_some_and(|previous| previous != next) {
                    return Err("image_depth_restore_mixed_layer");
                }
                action = Some(next);
                plan.inputs.push((piece, version.id));
                Ok(())
            })?;
            let action = action.ok_or(hole::READ_BEFORE_WRITE)?;
            let pieces = &mut plan.inputs[start..];
            pieces.sort_unstable_by_key(|(piece, _)| piece.bytes.base);
            let mut end = src_cell.bytes.base;
            for (piece, _) in pieces {
                if piece.bytes.base != end { return Err(hole::READ_BEFORE_WRITE); }
                end = history::checked_end(piece.bytes)?;
            }
            if end != history::checked_end(src_cell.bytes)? { return Err(hole::READ_BEFORE_WRITE); }
            if action != RestoreLayer::Sample {
                plan.outputs.push(dst_cell);
            }
            plan.push(layer, action);
        }
        Ok(plan)
    }

    fn push(&mut self, layer: u32, action: RestoreLayer) {
        if let Some(last) = self.runs.last_mut().filter(|last| last.first + last.count == layer && last.action == action) {
            last.count += 1;
        } else {
            self.runs.push(RestoreRun { first: layer, count: 1, action });
        }
    }

    /// B and J retain these exact source pieces and publish only after the
    /// whole recording succeeds. `inputs` are never destination receipts.
    pub(in crate::gpu::native_frame) fn inputs(&self) -> &[(history::Region, history::VersionId)] {
        &self.inputs
    }

    pub(in crate::gpu::native_frame) fn needs_recording(&self) -> bool {
        self.source.image != self.target.image
    }

    #[cfg(test)]
    pub(in crate::gpu::native_frame) fn recorded_ranges(&self) -> impl Iterator<Item = (u32, u32, Option<u32>)> + '_ {
        self.runs.iter().filter_map(|run| match run.action {
            RestoreLayer::Sample => None,
            RestoreLayer::Copy => Some((run.first, run.count, None)),
            RestoreLayer::Clear(value) => Some((run.first, run.count, Some(value))),
        })
    }
}

fn check_restore_window(layout: &history::ImageLayout, region: history::Region, span: Span) -> Result<(), &'static str> {
    layout.check_native_region(region)?;
    let bad = name::TARGET_DEPTH_LAYOUT_CHANGED;
    let window = depth_layer_window(layout, span.lo, span.first, span.count).ok_or(bad)?;
    let samples = u64::MAX >> (64 - layout.samples);
    if region.rect.is_some() || region.samples.is_some_and(|mask| mask != samples) || region.bytes != window {
        return Err(bad);
    }
    Ok(())
}

fn restore_cell(region: history::Region, layout: &history::ImageLayout, layer: u32) -> Option<history::Region> {
    let history::Resource::Image { id, surface, span } = region.resource else { return None };
    let bytes = layout.native_layer_bytes(span.lo, layer)?;
    let span = Span { first: layer, count: 1, ..span };
    Some(history::Region { resource: history::Resource::Image { id, surface, span }, bytes, ..region })
}

fn depth_layer_window(layout: &history::ImageLayout, level: u32, first: u32, count: u32) -> Option<GuestRange> {
    let head = layout.native_layer_bytes(level, first)?;
    let tail = layout.native_layer_bytes(level, first.checked_add(count.checked_sub(1)?)?)?;
    let end = history::checked_end(tail).ok()?;
    Some(GuestRange { base: head.base, len: end.checked_sub(head.base)? })
}

#[cfg(test)]
#[test]
fn n16f_depth_handoff_requires_every_current_d32_layer() {
    use super::super::version::History;
    use crate::gpu::native_frame::{detile::{NativeLayout, SurfaceDesc}, issue::seam::RangeMark};
    use history::{Access, Backing, Batch, Content, ImageLayout, Resource, ResourceHistory, Storage, Timeline, VerifiedWrites};
    use std::sync::Arc;

    let base = 0x10c97b0000;
    let native = Arc::new(NativeLayout::for_game(&SurfaceDesc { sw_mode: 24, format: 22,
        width: 1024, height: 1024, levels: 1, slices: 4, linear_pitch: None }).unwrap());
    let extent = vk::Extent3D { width: 1024, height: 1024, depth: 1 };
    let aspect = vk::ImageAspectFlags::DEPTH;
    let format = vk::Format::D32_SFLOAT;
    let bytes = GuestRange { base, len: 4 * native.slice_size };
    assert_eq!(bytes.len, 0x1000000);
    let layout = Arc::new(ImageLayout { format, aspect, extent, layers: 4, samples: 1, stride: native.slice_size,
        plane: bytes, layout: native, metadata: Arc::from([]) });
    let backing = Backing { allocation: 1, storage: Storage::Owned { bytes, offset: 0, lifetime: 1 },
        mark: RangeMark { map: 1, touched: 0, image: 0, cp: 0, copies: 0 }, watch: 1 };
    let span = Span { base, lo: 0, hi: 0, first: 0, count: 4 };
    let mut history = History::default();
    let mut register = |handle, related| {
        let surface = Surface { base, image: vk::Image::from_raw(handle), view: vk::ImageView::from_raw(handle),
            format, aspect, image_aspect: aspect, extent };
        let id = history.register(surface.image, related, layout.clone()).unwrap();
        history.bind_view(id, surface).unwrap();
        Region { resource: Resource::Image { id, surface, span }, bytes, rect: None, z: None, samples: None }
    };
    let source = register(1, None);
    let Resource::Image { id, surface, .. } = source.resource else { unreachable!() };
    let target = register(2, Some(id));
    let op = |seq| Operation { at: compute::At { queue: 48, submit: 1, packet: seq * 4, seq },
        batch: Batch { value: 1, timeline: Timeline::Queue(1) }, recording: 1, ordinal: 0 };
    let access = Access::Gpu { op: op(9), usage: Use::TransferSrc };
    let issue = |history: &mut History, layer, ids: &mut Vec<_>| {
        let region = restore_cell(source, &layout, layer).unwrap();
        let declaration = WriteDeclaration { op: op(u64::from(layer) + 1), output: 0,
            usage: Use::TransferDst, reach: region, load: Coverage::None, overwrite: Coverage::Whole };
        let store = Store { region, overwrite: Coverage::Whole, content: Content::Native, origin: None };
        let mut writes = vec![RecordedWrite::fixture(declaration, backing.clip(region.bytes).unwrap(), store)];
        history.publish(VerifiedWrites::check(&mut writes, |_| unreachable!()).unwrap(), &[], ids).unwrap();
    };
    let mut ids = Vec::new();
    for layer in 0..3 {
        issue(&mut history, layer, &mut ids);
    }
    let copy = |history: &History, run| DepthArrayRestore::plan(history, source, &[run], target, access, false, true);
    assert_eq!(copy(&history, backing).unwrap_err(), hole::READ_BEFORE_WRITE);
    issue(&mut history, 3, &mut ids);
    history.set_active(surface.image, false);
    assert_eq!(history.identity(surface), Err("resource_image_inactive"));
    let direct = DepthArrayRestore::plan(&history, source, &[backing], source, access, false, false).unwrap();
    assert!(!direct.needs_recording());
    let restore = copy(&history, backing).unwrap();
    assert_eq!(restore.recorded_ranges().collect::<Vec<_>>(), [(0, 4, None)]);
    assert_eq!(restore.inputs().iter().map(|&(_, id)| id).collect::<Vec<_>>(), ids);
    assert_eq!(restore.outputs.iter().map(|cell| cell.bytes.base).collect::<Vec<_>>(),
        [base, base + 0x400000, base + 0x800000, base + 0xc00000]);

    let trimmed = backing.clip(GuestRange { len: bytes.len - 1, ..bytes }).unwrap();
    assert!(copy(&history, trimmed).is_err());
    let other_storage = Backing { allocation: 2, ..backing };
    assert!(copy(&history, other_storage).is_err());
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// The caller supplies current retained runs after arranging queue order.
    /// Close any graphics side scope before handing the receipts to publication.
    pub(in crate::gpu::native_frame) fn record_depth_array_restore_receipts(
        &mut self, io: &mut Io<'_>, op: Operation, plan: &DepthArrayRestore,
        source_backing: &[history::Backing], out: &mut Vec<RecordedWrite>,
    ) -> Result<(), &'static str> {
        let access = history::Access::Gpu { op, usage: Use::TransferSrc };
        let mut producers = Vec::new();
        for &(piece, id) in plan.inputs() {
            let mut backing = source_backing.iter().filter_map(|run| run.clip(piece.bytes).ok());
            let current = backing.next().ok_or("resource_missing_backing")?;
            let others: Vec<history::Backing> = backing.collect();
            if !others.is_empty() && !self.carrying() { return Err(name::IMAGE_TWO_HOMES); }
            // Unit N2c, G487 carry: more than one retained run holds the piece's bytes. The version is checked against each of them (the same producer, clip,
            // CPU history and incarnation, `revalidate`), so the copy reads bytes every run vouches for; a run that fails stops the restore by its own name.
            // Counted `stand_in:two_homes_owed`. Strict and replays refuse as before.
            if !others.is_empty() {
                for other in others {
                    self.image_content_history().revalidate(id, piece, other, access)?;
                }
                self.owe_read(super::create::TWO_HOMES_OWED, piece.bytes.base);
            }
            let version = self.image_content_history().revalidate(id, piece, current, access)?;
            if let history::Producer::Gpu { ref write, .. } = version.producer
                && !producers.contains(&write.declaration().op)
            {
                producers.push(write.declaration().op);
            }
        }
        if !producers.is_empty() {
            let order = io.arena.queue_order()?;
            for producer in producers {
                if order.dependency(producer, access).map_err(|stop| stop.0)? != history::Dependency::Ready {
                    return Err("resource_transfer_dependency_pending");
                }
            }
        }
        if !plan.needs_recording() {
            for &(_, id) in plan.inputs() {
                self.resource_history().retain(id, op.batch)?;
            }
            return Ok(());
        }
        if !io.rec.graphics_queue() { return Err(depthcopy::QUEUE); }
        let mut jobs = Vec::with_capacity(plan.outputs.len());
        let mut inputs = plan.inputs().iter().peekable();
        for &reach in &plan.outputs {
            let history::Resource::Image { id, surface, span } = reach.resource else { return Err(name::TARGET_DEPTH_LAYOUT_CHANGED) };
            if self.image_content_history().identity(surface)? != id { return Err("resource_image_identity_changed"); }
            let run = plan.runs.iter().find(|run| (run.first..run.first + run.count).contains(&span.first))
                .ok_or(name::TARGET_DEPTH_LAYOUT_CHANGED)?;
            let content = match run.action {
                RestoreLayer::Clear(value) => depth_restore::plane_clear_content(plan.plane, value)?,
                RestoreLayer::Copy => history::Content::Native,
                RestoreLayer::Sample => return Err(name::TARGET_DEPTH_LAYOUT_CHANGED),
            };
            let layout = self.image_content_history().layout(id, surface.aspect)?;
            let src_layout = match inputs.peek().map(|(piece, _)| piece.resource) {
                Some(history::Resource::Image { id, surface, .. }) => self.image_content_history().layout(id, surface.aspect)?,
                _ => return Err(hole::READ_BEFORE_WRITE),
            };
            let src = src_layout.native_layer_bytes(span.lo, span.first).ok_or(name::TARGET_DEPTH_LAYOUT_CHANGED)?;
            if layout.native_layer_bytes(span.lo, span.first) != Some(reach.bytes) { return Err(name::TARGET_DEPTH_LAYOUT_CHANGED); }
            // The bound runs of the cell and the device ranges of its unbound blocks (a sparse target's non-resident block is the device's value:
            // the copy into it is dropped, so its source pieces have no destination). One job for each run of bound bytes.
            let backed = self.resource_backing_parts(io.arena, reach)?;
            jobs.extend(super::super::reachbacking::pair_restore_cell(reach, src, content, &backed, &mut inputs)?);
        }
        if inputs.next().is_some() { return Err(name::TARGET_DEPTH_LAYOUT_CHANGED); }
        for &(_, id) in plan.inputs() {
            self.resource_history().retain(id, op.batch)?;
        }
        if jobs.is_empty() && !plan.outputs.is_empty() {
            // Every destination cell lies in blocks no memory is bound to: the device drops the copy, nothing is stored and nothing is published.
            return Ok(());
        }
        record_image_initializations(io, op, &jobs, out, |io, _| self.record_depth_array_restore(io, plan))
    }

    /// The destination is private until B publishes its recorded pieces.
    /// Keep both images pinned and revalidate the input versions at publish.
    pub(in crate::gpu::native_frame) fn record_depth_array_restore(
        &mut self, io: &mut Io<'_>, plan: &DepthArrayRestore,
    ) -> Result<(), &'static str> {
        if !plan.needs_recording() {
            return Ok(());
        }
        depthcopy::gate(io.rec)?;
        let mut native = Vec::new();
        let mut out = Vec::new();
        let mut into = Vec::new();
        let mut clears = Vec::new();
        let mut bytes = 0u64;
        let target = plan.target;
        let source = plan.source;
        let copy_layers = |aspect_mask, run: &RestoreRun| vk::ImageSubresourceLayers {
            aspect_mask, mip_level: plan.level, base_array_layer: run.first, layer_count: run.count,
        };
        for run in &plan.runs {
            match run.action {
                RestoreLayer::Sample => return Err(name::TARGET_DEPTH_LAYOUT_CHANGED),
                RestoreLayer::Clear(value) => {
                    let range = vk::ImageSubresourceRange::default().aspect_mask(target.aspect)
                        .base_mip_level(plan.level).level_count(1).base_array_layer(run.first).layer_count(run.count);
                    clears.push((range, value));
                }
                RestoreLayer::Copy if source.aspect == target.aspect => {
                    native.push(vk::ImageCopy::default().src_subresource(copy_layers(source.aspect, run))
                        .dst_subresource(copy_layers(target.aspect, run)).extent(plan.extent));
                }
                RestoreLayer::Copy => {
                    let texel = format_table::aspect_bytes(target.format, target.aspect).ok_or(name::IMAGE_UPLOAD)?;
                    let len = [plan.extent.width, plan.extent.height, run.count].into_iter()
                        .try_fold(u64::from(texel), |size, n| size.checked_mul(u64::from(n))).ok_or(name::IMAGE_UPLOAD)?;
                    let copy = |aspect| vk::BufferImageCopy::default().buffer_offset(bytes)
                        .image_subresource(copy_layers(aspect, run)).image_extent(plan.extent);
                    out.push(copy(source.aspect));
                    into.push(copy(target.aspect));
                    bytes = bytes.checked_add(len).and_then(|end| end.checked_next_multiple_of(4)).ok_or(name::IMAGE_UPLOAD)?;
                }
            }
        }
        let scratch = (bytes != 0).then(|| self.scratch_for(bytes).map_err(|_| name::IMAGE_UPLOAD)).transpose()?;
        depthcopy::scoped(io, |io| {
            depthcopy::open(io.rec)?;
            if !native.is_empty() || scratch.is_some() {
                io.rec.image_use(source.image, source.image_aspect, Use::TransferSrc);
            }
            io.rec.image_use(target.image, target.image_aspect, Use::TransferDst);
            let cmd = io.rec.cmd();
            if let Some(why) = io.rec.failed().or_else(|| (cmd == vk::CommandBuffer::null()).then_some(name::IMAGE_UPLOAD)) {
                return Err(why);
            }
            if !native.is_empty() || scratch.is_some() {
                let device = &self.device().device;
                unsafe {
                    if !native.is_empty() {
                        device.cmd_copy_image(cmd, source.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            target.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &native);
                    }
                    if let Some(scratch) = scratch {
                        let buffer = scratch.begin(device, cmd);
                        let barrier = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                            .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
                        device.cmd_copy_image_to_buffer(cmd, source.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buffer, &out);
                        device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER,
                            vk::DependencyFlags::empty(), &[barrier], &[], &[]);
                        device.cmd_copy_buffer_to_image(cmd, buffer, target.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &into);
                    }
                }
            }
            for (range, value) in clears {
                depth_restore::record_import_clear(io.rec, cmd, target, range, plan.plane, value)?;
            }
            Ok(())
        })
    }
}

pub(in crate::gpu::native_frame::images) const PLANE_IMPORT_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/planes.rs::observe_preflight_imports", check: "image.depth.import",
    part: "0|1", prerequisite: "target and source plane applicability", ..wi::HOST_STAGING_ROW
};

/// One piece of a plane's pending fill whose map is no identity: the pixels of the metadata it holds (`rects`, as `step` apart: the pixels `(x + i * step, y + j * step)` of each
/// rectangle, `step` 1 the plain rectangle, 2 one lane of the 2 by 2 pixel quads of FMASK byte elements) are gathered through `map` (`samplemap.rs`).
#[derive(Clone)]
pub(in crate::gpu::native_frame::images) struct SampleGather {
    pub fill: metaclear::MetaFill,
    pub plane: &'static str,
    pub map: metaclear::SampleMap,
    pub step: u32,
    pub rects: Vec<metaclear::AreaRect>,
}

/// What a plane's fill piece did, as `aux_plane_fill` judges it: nothing to the colours (and why), or the gathers its tiles ask.
enum PieceVerdict {
    Unchanged(&'static str),
    Gather(Vec<(metaclear::SampleMap, u32, Vec<metaclear::AreaRect>)>),
}

/// The words of "unchanged" for a CMASK piece: the one nibble's meaning, or the tiles that stay.
fn cmask_unchanged_means(word: u32, samples: u32, beside_dcc: bool) -> &'static str {
    match metaclear::cmask_state(word, samples) {
        Ok(metaclear::CmaskState::Uncompressed { .. }) => "colours expanded",
        Ok(metaclear::CmaskState::Fmask0ColorExpanded) if beside_dcc => "FMASK reads sample 0, colour from the DCC clear",
        _ => "every tile stays as the colours are",
    }
}

/// The plane of a colour target's metadata a pending fill is judged over (`meta_aux_pending`).
#[derive(Clone, Copy)]
enum AuxPlane {
    /// The CMASK of a target that has DCC; `beside_dcc`: the DCC's own fill is pending too.
    Cmask { beside_dcc: bool },
    Fmask,
}

struct ImportDecision {
    arm: &'static str,
    result: Result<(), &'static str>,
}

impl ImportDecision {
    #[inline(always)]
    const fn pass(arm: &'static str) -> Self { Self { arm, result: Ok(()) } }

    #[inline(always)]
    const fn refuse(arm: &'static str, why: &'static str) -> Self { Self { arm, result: Err(why) } }
}


/// The copy regions of a plane through a buffer: one per level (`vkCmdCopyImageToBuffer` and `vkCmdCopyBufferToImage` take one
/// `imageSubresource.mipLevel` a region, Vulkan spec, VkBufferImageCopy), each holding `layers` layers of `max(width >> level, 1) x
/// max(height >> level, 1)` texels one after the other (VkBufferImageCopy: with `bufferRowLength` and `bufferImageHeight` zero the
/// texels are tightly packed, a layer after a layer). A level starts at a buffer offset that is a multiple of 4 (VkBufferImageCopy
/// valid usage: `bufferOffset` of a depth or stencil format image is a multiple of 4). Returns (level, buffer offset, extent) and
/// the buffer's bytes. One level gives the one region at offset 0 the copy always had. Pure; no cost beyond a short vector.
pub(in crate::gpu::native_frame::images) fn level_plane_regions(width: u32, height: u32, levels: u32, layers: u32, texel: u64) -> (Vec<(u32, u64, vk::Extent3D)>, u64) {
    let mut at = 0u64;
    let spans = (0..levels).map(|level| {
        let extent = vk::Extent3D { width: (width >> level).max(1), height: (height >> level).max(1), depth: 1 };
        let offset = at;
        at = (at + u64::from(extent.width) * u64::from(extent.height) * u64::from(layers) * texel).next_multiple_of(4);
        (level, offset, extent)
    }).collect();
    (spans, at)
}

fn grow_copy_regions(aspect: vk::ImageAspectFlags, levels: u32, layers: u32, width: u32, height: u32) -> Vec<vk::ImageCopy> {
    // vkCmdCopyImage (00142, 00143, 12201): each mask "must specify aspects present" and depth/stencil masks
    // "must match". Growth preserves the format, so one region can copy both aspects. The single-bit rule
    // (VUID-VkBufferImageCopy-aspectMask-09103) applies to copies between a buffer and an image.
    (0..levels)
        .map(|level| {
            let sub = vk::ImageSubresourceLayers { aspect_mask: aspect, mip_level: level, base_array_layer: 0, layer_count: layers };
            vk::ImageCopy::default()
                .src_subresource(sub)
                .dst_subresource(sub)
                .extent(vk::Extent3D { width: (width >> level).max(1), height: (height >> level).max(1), depth: 1 })
        })
        .collect()
}

/// The copy regions of a volume made again (`regrow_volume_target`): each level whole. Vulkan, `VkImageCopy`: for a 3D image `baseArrayLayer` is 0 and
/// `layerCount` 1 (VUID-VkImageCopy-srcImage-08793 and its destination form), the depth is the extent's `depth`, halved per level like the sizes.
fn volume_copy_regions(aspect: vk::ImageAspectFlags, levels: u32, width: u32, height: u32, depth: u32) -> Vec<vk::ImageCopy> {
    (0..levels)
        .map(|level| {
            let sub = vk::ImageSubresourceLayers { aspect_mask: aspect, mip_level: level, base_array_layer: 0, layer_count: 1 };
            vk::ImageCopy::default()
                .src_subresource(sub)
                .dst_subresource(sub)
                .extent(vk::Extent3D { width: (width >> level).max(1), height: (height >> level).max(1), depth: (depth >> level).max(1) })
        })
        .collect()
}

#[cfg(test)]
#[test]
fn depthslice_grow_copy_uses_matching_aspects_present_in_both_images() {
    use vk::{Format, ImageAspectFlags as A};
    for (format, expected, levels) in [
        (Format::D16_UNORM, A::DEPTH, 1),
        (Format::D32_SFLOAT, A::DEPTH, 1),
        (Format::S8_UINT, A::STENCIL, 1),
        (Format::D32_SFLOAT_S8_UINT, A::DEPTH | A::STENCIL, 1),
        (Format::R8G8B8A8_UNORM, A::COLOR, 3),
    ] {
        // regrow gives both images the old format and copies only the original layers.
        let present = vkformat::image_aspects(format);
        let regions = grow_copy_regions(present, levels, 3, 17, 9);
        assert_eq!(regions.len(), levels as usize);
        for (level, region) in regions.into_iter().enumerate() {
            let src = region.src_subresource;
            let dst = region.dst_subresource;
            assert!(present.contains(src.aspect_mask) && present.contains(dst.aspect_mask));
            assert_eq!(src.aspect_mask, expected, "{format:?}");
            assert_eq!(dst.aspect_mask, src.aspect_mask, "{format:?}");
            for sub in [src, dst] {
                assert_eq!((sub.mip_level, sub.base_array_layer, sub.layer_count), (level as u32, 0, 3));
            }
            assert_eq!((region.extent.width, region.extent.height, region.extent.depth), (17 >> level, 9 >> level, 1));
        }
    }
}

/// What the store knows of a surface it holds, for the rules below.
#[derive(Clone, Copy, Debug)]
pub(in crate::gpu::native_frame::images) struct SurfaceFacts {
    pub(in crate::gpu::native_frame::images) made: Made,
    pub(in crate::gpu::native_frame::images) format: vk::Format,
    pub(in crate::gpu::native_frame::images) width: u32,
    pub(in crate::gpu::native_frame::images) height: u32,
    pub(in crate::gpu::native_frame::images) levels: u32,
    pub(in crate::gpu::native_frame::images) layers: u32,
    pub(in crate::gpu::native_frame::images) sw_mode: u32,
    /// Samples per pixel: a plane of memory is read or handed over only between surfaces of one sample count.
    pub(in crate::gpu::native_frame::images) samples: u32,
    /// A volume (`TYPE_3D`): never a depth plane or a stencil plane. Its depth in slices.
    pub(in crate::gpu::native_frame::images) volume: bool,
    /// A recorded or attempted write of this frame, or recorded work of an earlier frame wrote it.
    pub(in crate::gpu::native_frame::images) written: bool,
}

/// Whether a T# reads the depth plane of a depth image: a float (or 16-bit unorm) texture of the image's own size over
/// the memory of a depth format of its family (R32 over D32 and D32 with stencil, R16 over D16). The view is of the
/// image's depth aspect.
pub(in crate::gpu::native_frame::images) fn reads_depth_plane(e: &SurfaceFacts, s: &TextureSpec) -> bool {
    !e.volume && s.dim != Dim::D3 && e.samples == s.samples && (e.width, e.height, e.sw_mode) == (s.t.width, s.t.height, s.t.sw_mode) && vkformat::depth_family(s.format).contains(&e.format)
}

/// The depth format whose bytes are the colour format's, for an image that is sampled with depth comparison: D16_UNORM holds
/// 16-bit unorm texels (R16_UNORM's bytes) and D32_SFLOAT 32-bit float texels (R32_SFLOAT's). Vulkan: "VK_FORMAT_D16_UNORM: a
/// one-component, 16-bit unsigned normalized format that has a single 16-bit depth component", "VK_FORMAT_D32_SFLOAT: a
/// one-component, 32-bit signed floating-point format that has 32-bits in the depth component"; `vkCmdCopyBufferToImage` on the
/// depth aspect of either reads those texels as they are (`saved_depth_fits`). See also `vkformat::depth_family`.
/// Any other colour format has no depth twin: its compare read is the named refusal `compare_on_color_format`.
pub(in crate::gpu::native_frame::images) fn depth_twin(format: vk::Format) -> Option<vk::Format> {
    match format {
        vk::Format::R16_UNORM => Some(vk::Format::D16_UNORM),
        vk::Format::R32_SFLOAT => Some(vk::Format::D32_SFLOAT),
        _ => None,
    }
}

/// A depth bind over a surface an earlier read made: the read made a colour image (R32 over the depth plane) because no
/// bind had come yet (the first frame of a session, or a one-frame replay). It is replaced by the depth image when
/// everything that image holds came from reads only (never written, by a recorded or an attempted write, in this frame
/// or an earlier one), its format is the depth family's colour format, and its size is the target's. The
/// depth image is filled from the same source (the save), and has as many layers as the larger of the read's and the
/// target's (one array image, each slice rendered through a layer view). Anything else keeps `surface_alias_mismatch`.
pub(in crate::gpu::native_frame::images) fn replaces_depth_read(e: &SurfaceFacts, t: &TargetSpec) -> bool {
    !e.written && holds_depth_plane(e, t)
}

/// The image a read made of a depth target's depth plane (see [`replaces_depth_read`]) whether or not a command wrote it: a
/// colour image of the depth family's colour format, the target's size and swizzle mode, one level. A written one hands its
/// bytes to the depth image (`NativeImages::import_plane`); an unwritten one is the save's, which the depth image is made
/// from. Another shape of the memory is the reshape rule's.
pub(in crate::gpu::native_frame::images) fn holds_depth_plane(e: &SurfaceFacts, t: &TargetSpec) -> bool {
    e.made == Made::Texture
        && !e.volume
        && e.samples == t.samples
        && e.format != t.format
        && t.conv == DepthConv::Exact
        && vkformat::depth_family(e.format).contains(&t.format)
        && (e.width, e.height, e.levels, e.sw_mode) == (t.width, t.height, 1, t.sw_mode)
}

/// A depth bind whose stencil plane has an image of its own made by a read (an 8-bit texture of the plane's memory):
/// replaced by the stencil aspect of the depth image under the same rule as [`replaces_depth_read`].
pub(in crate::gpu::native_frame::images) fn replaces_stencil_read(e: &SurfaceFacts, t: &TargetSpec) -> bool {
    !e.written && holds_stencil_plane(e, t)
}

/// The image a read or a clear made of a depth target's stencil plane, written or not: an 8-bit unsigned texture of the
/// target's size with one level and one layer, in the stencil plane's own swizzle mode (DB_STENCIL_INFO). A written one
/// hands its bytes to the stencil aspect of the depth image (`NativeImages::import_plane`).
pub(in crate::gpu::native_frame::images) fn holds_stencil_plane(e: &SurfaceFacts, t: &TargetSpec) -> bool {
    e.made == Made::Texture && !e.volume && e.samples == t.samples && e.format == vk::Format::R8_UINT && (e.width, e.height, e.levels, e.layers) == (t.width, t.height, 1, 1) && e.sw_mode == t.stencil_sw_mode
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// [`holds_stencil_plane`] for an image of more layers than one: the export makes the stencil plane's image with the depth
    /// image's layers (`depth_plane_to_colour`), one stencil layer per depth layer, so an 8-bit image of the target's size and
    /// stencil swizzle mode with up to as many layers as the depth image the bind makes (the target's, or the depth plane's colour
    /// image's when that has more: `target_import_layout`) is the plane. One field read for the layer count and the shape of the
    /// earlier function; the depth plane's facts only for an image of more than one layer.
    pub(in crate::gpu::native_frame::images) fn holds_stencil_plane_here(&self, e: &SurfaceFacts, t: &TargetSpec) -> bool {
        if holds_stencil_plane(e, t) {
            return true;
        }
        let depth_layers = self.facts(t.base).filter(|f| holds_depth_plane(f, t)).map_or(t.layers, |f| t.layers.max(f.layers));
        e.layers > 1 && e.layers <= depth_layers
            && holds_stencil_plane(&SurfaceFacts { layers: 1, ..*e }, t)
    }
}

/// Whether a T# at a depth image's stencil base reads that image's stencil plane: a plain 8-bit unsigned 2D texture of
/// the image's own size, one level and one layer, read and not stored to. Vulkan reads the stencil aspect of a depth and
/// stencil format as an unsigned integer image of 8 bits, so the T#'s class is the aspect's.
pub(in crate::gpu::native_frame::images) fn stencil_fits(e: &SurfaceFacts, s: &TextureSpec, write: bool) -> bool {
    !write && e.samples == 1 && s.format == vk::Format::R8_UINT && s.dim == Dim::D2 && (s.t.width, s.t.height) == (e.width, e.height) && s.levels == 1 && s.layers == 1 && e.layers >= 1
}

/// A target's frame-start names after a metadata clear: the names of the metadata cleared (`dropped`) are gone, and so is
/// [`name::CARRY_INCOMPLETE`] when the clear covered every aspect of the image (`whole`): a whole-image clear writes what
/// the earlier frame's native draws may have left unwritten, so nothing of the carried contents is read any more.
pub(in crate::gpu::native_frame::images) fn pending_after_meta_clear(pending: &[String], dropped: &[&str], whole: bool) -> Vec<String> {
    pending.iter().filter(|n| !dropped.contains(&n.as_str()) && !(whole && n.as_str() == name::CARRY_INCOMPLETE)).cloned().collect()
}

/// The fill a metadata bind clears, and the slices the clear covers (None: the whole image). A target bound to slices
/// `slice..slice + count` of an array of `layers` slices whose metadata is `size` bytes from `lo`: addrlib sizes DCC and HTILE as
/// the bytes of one slice times the slices (Gfx10Lib `HwlComputeDccInfo`, `HwlComputeHtileInfo`), each slice in its own run. The
/// whole extent is looked up first (`Pending::find`); on a partial find the run of the bound slices (`slice_run`) is looked up, and
/// a fill that holds all of it clears those slices only. When anything was found the whole extent is taken, so a later bind never
/// sees it: a bind of writable metadata may overwrite any byte in it. Cost per bind: two interval lookups and one take over the
/// pending fills (a short list), no allocation, no device work.
pub(in crate::gpu::native_frame::images) fn fill_pick(meta: &mut metaclear::Pending, lo: u64, size: u64, layers: u32, slice: u32, count: u32) -> (metaclear::Found, Option<(u32, u32)>) {
    let (found, slices) = find_fill(meta, lo, size, layers, slice, count);
    if found != metaclear::Found::None {
        meta.take(lo, lo + size);
    }
    (found, slices)
}

pub(in crate::gpu::native_frame::images) fn find_fill(meta: &metaclear::Pending, lo: u64, size: u64, layers: u32, slice: u32, count: u32) -> (metaclear::Found, Option<(u32, u32)>) {
    let Some(end) = lo.checked_add(size) else { return (metaclear::Found::None, None) };
    let found = meta.find(lo, end);
    let mut slices = None;
    let found = match found {
        metaclear::Found::Partial(_) => match slice_run(lo, size, layers, slice, count) {
            Some((slo, shi)) => match meta.find(slo, shi) {
                metaclear::Found::Whole(f) => {
                    slices = Some((slice, count));
                    metaclear::Found::Whole(f)
                }
                _ => found,
            },
            None => found,
        },
        other => other,
    };
    (found, slices)
}

/// The start holes of a depth image that matter to a read of one plane: the stencil plane's contents are
/// `target_stencil`, the depth plane's `target_depth`; the others are of the surface as a whole.
pub(in crate::gpu::native_frame::images) fn plane_holes(pending: &[String], stencil: bool) -> impl Iterator<Item = &String> {
    pending.iter().filter(move |n| match n.as_str() {
        name::TARGET_STENCIL => stencil,
        "target_depth" => !stencil,
        _ => true,
    })
}

/// An exact pending metadata fill with a clear value in the held image's format.
#[derive(Clone, Copy)]
pub(in crate::gpu::native_frame::images) struct TextureDccClear {
    pub(in crate::gpu::native_frame::images) value: vk::ClearColorValue,
    fill: metaclear::MetaFill,
    /// The clear code of the fill; None: a whole comp to single fill over data bytes that are a held one-byte fill, whose colour is that fill's (`single_fill_value`).
    code: Option<metaclear::DccCode>,
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// Takes the image at `base` out of the store for good (its handles stay known to the recorder; the caller owns the
    /// entry): like [`NativeImages::retire`], which sends it to the graveyard, but the caller still needs it.
    pub(in crate::gpu::native_frame::images) fn take_surface(&mut self, base: u64) -> Option<Entry> {
        let old = self.surf_remove(&base)?;
        self.depth_bindings.stencil_of.retain(|_, d| *d != base);
        Some(old)
    }

    /// An image taken by [`NativeImages::take_surface`] for a depth bind that did not happen: back in the store, and the
    /// depth image the bind made (if it got that far) in the graveyard. Returns the refusal to give.
    pub(in crate::gpu::native_frame::images) fn put_back_planes(&mut self, planes: Vec<(u64, PlaneOf, Entry)>, why: &'static str) -> &'static str {
        for (base, plane, old) in planes {
            if plane == PlaneOf::Depth && !self.relend(base) {
                self.retire(base);
            }
            self.surf_insert(base, old);
        }
        why
    }

    /// The ledger's recorded and refused rows of `base` for layers below `layers` (a plane image's writers).
    pub(in crate::gpu::native_frame::images) fn keep_rows(&self, base: u64, layers: u32) -> KeptRows {
        let of = |set: &BTreeSet<(u64, u32, u32)>| -> Vec<(u64, u32, u32)> { set.range((base, 0, 0)..=(base, u32::MAX, u32::MAX)).filter(|k| k.2 < layers).copied().collect() };
        KeptRows { recorded: of(&self.contents.ledger.recorded), refused: of(&self.contents.ledger.refused), cover: self.contents.ledger.cover_below(base, layers), layers }
    }

    /// Puts the rows [`NativeImages::keep_rows`] kept back over what the creation of the image recorded.
    pub(in crate::gpu::native_frame::images) fn restore_rows(&mut self, base: u64, kept: KeptRows) {
        let layers = kept.layers;
        let of = |set: &BTreeSet<(u64, u32, u32)>| -> Vec<(u64, u32, u32)> { set.range((base, 0, 0)..=(base, u32::MAX, u32::MAX)).filter(|k| k.2 < layers).copied().collect() };
        for k in of(&self.contents.ledger.recorded) {
            self.contents.ledger.recorded.remove(&k);
        }
        for k in of(&self.contents.ledger.refused) {
            self.contents.ledger.refused.remove(&k);
        }
        self.contents.ledger.recorded.extend(kept.recorded);
        self.contents.ledger.refused.extend(kept.refused);
        self.contents.ledger.put_cover_below(base, layers, kept.cover);
    }

    /// The planes of a depth target that colour images held (`holds_depth_plane`, `holds_stencil_plane`): the bytes of each
    /// written one are copied into the depth image's depth or stencil aspect, and its flags carry over. An image only reads
    /// made (nothing wrote it) is the save's own, and the depth image already holds the save, so it only leaves.
    ///
    /// The copy is the one a native engine makes between a colour image and a depth or stencil aspect: Vulkan does not allow
    /// `vkCmdCopyImage` between them (VUID-vkCmdCopyImage-srcImage-01548: the formats must match), but a buffer carries
    /// the texels: `vkCmdCopyImageToBuffer` of the colour image, a transfer barrier, then `vkCmdCopyBufferToImage` into the
    /// aspect. The buffer's texels are the plane's format (R32_SFLOAT and D32_SFLOAT are both 32-bit floats, R16_UNORM and
    /// D16_UNORM both 16-bit unorm, R8_UINT and the stencil aspect both 8 bits; Vulkan spec, "Depth/Stencil Aspect
    /// Copies"). Cost: once per plane when the depth image is first bound over a written plane image, one device-local
    /// buffer of the plane's bytes and two transfer commands; a carried frame pays nothing.
    pub(in crate::gpu::native_frame::images) fn preflight_imports(&self, t: &TargetSpec, proof: DepthLayout) -> Result<(), &'static str> {
        self.preflight_imports_with::<false>(t, proof, None, false, None, |_, _, _| {})
    }

    #[inline(always)]
    pub(in crate::gpu::native_frame::images) fn preflight_imports_for_target<const MARK: bool>(
        &self, t: &TargetSpec, proof: DepthLayout, shadow: Option<&mut Visit<'_>>,
    ) -> Result<(), &'static str> {
        self.preflight_imports_for_bind::<MARK>(t, proof, shadow, None)
    }

    /// The import preflight of a bind that proved the clear its `meta_clear` will record (`whole_depth_clear`): the layers of the
    /// depth plane that clear writes, which lets a written colour copy of an HTILE-backed plane give way to it (`colour_source_cleared`).
    #[inline(always)]
    pub(in crate::gpu::native_frame::images) fn preflight_imports_for_bind<const MARK: bool>(
        &self, t: &TargetSpec, proof: DepthLayout, shadow: Option<&mut Visit<'_>>, clear: Option<(u32, u32)>,
    ) -> Result<(), &'static str> {
        self.preflight_imports_with::<MARK>(t, proof, shadow, false, clear, |_, _, _| {})
    }

    /// The depth layers a bind's recorded HTILE clear will write over the whole plane, proved before the colour copy of the plane is
    /// given up: the exact conditions `meta_clear` and `htile_record_clear` ask, read without recording. A pending fill of the whole
    /// metadata (`MetaBind::depth_clear`), whose word is the fast-clear word of the depth clear the registers hold now (`htile_clear`:
    /// a word that is not that one, an interior D16 value, a stencil layout or a partial or absent fill proves nothing), over the
    /// layout this bind proved (`matches_target`, the metadata extent of the bound layers), a depth-only one-sample target (a
    /// multisample bind may defer its clear to a job), and graphics work that can record the clear. Pure reads.
    pub(in crate::gpu::native_frame::images) fn whole_depth_clear(&self, rec: &dyn Recorder, t: &TargetSpec, meta: Option<&MetaBind>, proof: DepthLayout) -> Option<(u32, u32)> {
        let m = meta?;
        if !t.compressed || t.stencil || !t.has_depth() || t.samples != 1 || !rec.graphics_work_offered() || self.refills.meta.is_empty() {
            return None;
        }
        let (_, slices, value) = m.depth_clear(&self.refills.meta, t, t.layers)?;
        let prefix = GuestRange { base: m.base, len: m.size.ok()? };
        let plane = proof.depth?;
        if value.stencil.is_some() || !proof.matches_target(t, m.htile_layout())
            || proof.htile_plane().and_then(|p| p.htile_layers((0, t.layers))) != Some(prefix)
            || slices.0.checked_add(slices.1).is_none_or(|end| end > t.layers)
            || proof.htile_plane().and_then(|p| p.htile_layers(slices)).is_none()
            || plane.check(DsPlane::Depth, plane, (0, 1), slices).is_err()
        {
            return None;
        }
        Some(slices)
    }

    #[inline(always)]
    fn preflight_imports_with<const MARK: bool>(
        &self, t: &TargetSpec, proof: DepthLayout, mut shadow: Option<&mut Visit<'_>>, conditional: bool,
        clear: Option<(u32, u32)>, mut record: impl FnMut(DsPlane, u64, Result<(), &'static str>),
    ) -> Result<(), &'static str> {
        use rdna::seal::{Evaluation, Provenance, RowKey};
        let mut check = |base, which| {
            let result = if MARK && let Some(visit) = &mut shadow {
                let row = RowKey { family: "wifdraw", owner: "images/planes.rs::observe_preflight_imports",
                    check: "draw.depth.import_plane_preflight", part: "color slot or depth plane",
                    prerequisite: "applicable target bind descendant" };
                let (scenario, provenance) = if conditional { ("assume_plane_import", Provenance::Premise {
                    missing: "the validated depth target reaches plane import",
                    preserved: "command-local source plane, target layout and recorded transfer offer",
                }) } else { ("plane_import", Provenance::Exact {
                    facts: "command-local source plane, target layout and recorded transfer offer",
                }) };
                let class = if which == DsPlane::Depth { "depth" } else { "stencil" };
                let generation = self.active.surfaces.get(&base).map_or(0, |entry| entry.image.as_raw());
                let offered = self.refills.transfer_caps.map(|caps| caps.depth_range_unrestricted)
                    .or_else(|| crate::gpu::vk::try_ctx().map(|ctx| ctx.direct.as_ref().is_some_and(|d| d.capabilities.depth_range_unrestricted)));
                let offer = offered.map_or(0, |available| u64::from(available) + 1);
                let result = if let Some(mut evaluation) = visit.resource_evaluation(row, scenario, class, provenance, generation, offer, "depth_plane_import") {
                    self.take_import(&mut evaluation, t, proof, base, which, clear).result
                } else if conditional {
                    self.decide_import(&mut Evaluation::<SealOff>::off(), t, proof, base, which, clear).result
                } else {
                    self.preflight_import_with(t, proof, base, which, clear)
                };
                let part = u8::from(which == DsPlane::Stencil);
                visit.named(IMPORT_PREFLIGHT, part, Outcome::Exact(result.is_ok()), Some(base), result.err().unwrap_or("-"));
                result
            } else if conditional {
                self.decide_import(&mut Evaluation::<SealOff>::off(), t, proof, base, which, clear).result
            } else {
                self.preflight_import_with(t, proof, base, which, clear)
            };
            if MARK { record(which, base, result); }
            result
        };
        check(t.base, DsPlane::Depth)?;
        if t.stencil {
            check(t.stencil_base, DsPlane::Stencil)?;
        }
        Ok(())
    }

    #[inline(always)]
    pub(in crate::gpu::native_frame::images) fn preflight_import(&self, t: &TargetSpec, proof: DepthLayout, base: u64, which: DsPlane) -> Result<(), &'static str> {
        self.preflight_import_with(t, proof, base, which, None)
    }

    #[inline(always)]
    fn preflight_import_with(&self, t: &TargetSpec, proof: DepthLayout, base: u64, which: DsPlane, clear: Option<(u32, u32)>) -> Result<(), &'static str> {
        wi::with_image_evaluation_in(
            &self.contents.ledger.diagnostics, PLANE_IMPORT_ROW, PLANE_IMPORT_ROW.prerequisite,
            match which { DsPlane::Depth => "depth import", DsPlane::Stencil => "stencil import" },
            |eval| self.take_import(eval, t, proof, base, which, clear),
            || self.take_import(&mut Evaluation::<SealOff>::off(), t, proof, base, which, clear),
        ).result
    }

    #[inline(always)]
    fn take_import<P: EvaluationPolicy>(
        &self, evaluation: &mut Evaluation<'_, P>, t: &TargetSpec, proof: DepthLayout, base: u64, which: DsPlane,
        clear: Option<(u32, u32)>,
    ) -> ImportDecision {
        let import = self.decide_import(evaluation, t, proof, base, which, clear);
        rdna::consume_decision!(P, evaluation, "image.depth.import.consume", import)
    }

    #[inline(always)]
    fn decide_import<P: EvaluationPolicy>(
        &self, evaluation: &mut Evaluation<'_, P>, t: &TargetSpec, proof: DepthLayout, base: u64, which: DsPlane,
        clear: Option<(u32, u32)>,
    ) -> ImportDecision {
        let Some(f) = self.facts(base) else {
            return rdna::decide!(P, evaluation, "image.depth.import.source_absent", ImportDecision::pass("source_absent"));
        };
        let matches = match which {
            DsPlane::Depth => holds_depth_plane(&f, t),
            DsPlane::Stencil => self.holds_stencil_plane_here(&f, t),
        };
        if !matches {
            if which == DsPlane::Stencil {
                let owner = self.depth_bindings.stencil_of.get(&base);
                // A stencil-only target directly owns its plane at its image base.
                // The alias map tracks only a stencil plane at a separate base.
                let owns_own_base = owner.is_none() && base == t.base && !t.has_depth()
                    && f.made == Made::Depth && f.format == t.format
                    && self.active.surfaces[&base].depth_layout.is_some_and(|d| {
                        d.depth.is_none() && d.stencil.is_some_and(|s| s.range().base == base)
                    });
                if owner != Some(&t.base) && !owns_own_base {
                    return rdna::decide!(P, evaluation, "image.depth.import.foreign_stencil",
                        ImportDecision::refuse("foreign_stencil_incarnation", name::SURFACE_ALIAS));
                }
                return rdna::decide!(P, evaluation, "image.depth.import.owned_stencil", ImportDecision::pass("owned_stencil_incarnation"));
            }
            return rdna::decide!(P, evaluation, "image.depth.import.depth_alias", ImportDecision::pass("depth_source_is_not_a_plane"));
        }
        let e = &self.active.surfaces[&base];
        if e.bound_writer == Some((self.contents.frame_no, self.contents.ledger.cmd)) {
            return rdna::decide!(P, evaluation, "image.depth.import.bound",
                ImportDecision::refuse("source_bound_for_current_write", name::SURFACE_ALIAS));
        }
        if !self.wrote(base, e) {
            return rdna::decide!(P, evaluation, "image.depth.import.unwritten", ImportDecision::pass("unwritten_plane"));
        }
        let plane = match proof.plane(which) {
            Ok(plane) => plane,
            Err(why) => return ImportDecision::refuse("plane_layout_missing", why),
        };
        // A whole-plane clear can replace the old values directly. Its range
        // must cover the held image too, including layers outside the bind.
        let replacement = clear.and_then(|layers| match plane.colour_source_cleared(which, base, e, layers) {
            Ok(()) => Some(Ok("written_plane_overwritten_by_recorded_htile_clear")),
            Err(why) if why != which.storage_error() => Some(Err(why)),
            Err(_) => None,
        });
        let proved = if let Some(replacement) = replacement {
            replacement
        } else {
            // A written multisampled plane goes back sample for sample through
            // a native copy or a sample pass that preserves the values.
            if t.samples != 1
                && let Err(why) = plane_msaa::route(self.plane_msaa_offer(), plane_msaa::Dir::Import, which, t.format, f.format, t.samples)
            {
                return rdna::decide!(P, evaluation, "image.depth.import.multisample",
                    ImportDecision::refuse("written_multisample_source", why));
            }
            // A current lend supplies the existing native representation.
            let lent = match which {
                DsPlane::Depth => self.depth_import_matches(t, proof, base, e),
                DsPlane::Stencil => t.stencil_tiled && self.active.surfaces.get(&t.base).is_some_and(|c| self.depth_import_matches(t, proof, t.base, c)) && self.lend_stencil_matches(t),
            };
            let storage = if lent { Ok(()) } else { plane.colour_source(which, base, e) };
            if storage.is_ok() {
                if which == DsPlane::Depth && t.format != vk::Format::D16_UNORM && !self.transfer_caps().depth_range_unrestricted {
                    return rdna::decide!(P, evaluation, "image.depth.import.depth_range",
                        ImportDecision::refuse("depth_range_offer_missing", IMAGE_REFILL_DEPTH_RANGE));
                }
                if lent {
                    return rdna::decide!(P, evaluation, "image.depth.import.written_plane_lent_back", ImportDecision::pass("written_plane_lent_back"));
                }
            }
            storage.map(|()| "written_plane_layout_proved")
        };
        match proved {
            Ok(label) => rdna::decide!(P, evaluation, "image.depth.import.written_compatible", ImportDecision::pass(label)),
            Err(why) => rdna::decide!(P, evaluation, "image.depth.import.written_incompatible", ImportDecision::refuse(why, why)),
        }
    }

    pub(in crate::gpu::native_frame::images) fn observe_preflight_imports(&self, t: &TargetSpec, proof: DepthLayout, evidence: &mut crate::gpu::native_frame::issue::allwhy::Evidence,
        shadow: Option<&mut Visit<'_>>) {
        use crate::gpu::native_frame::issue::allwhy::what_if::wifimg as w;
        if !t.stencil {
            self.contents.ledger.diagnostics.what_if(|v| v.check(w::DEPTH_IMPORT, DsPlane::Stencil as u8,
                Outcome::NotApplicable("target_has_no_stencil"), Some(t.stencil_base), None));
        }
        let _ = self.preflight_imports_with::<true>(t, proof, shadow, true, None, |which, base, result| {
            self.contents.ledger.diagnostics.what_if(|v| v.result(w::DEPTH_IMPORT, which as u8, &result, Some(base)));
            if let Err(why) = result {
                evidence.failure(why);
                evidence.detail(why, format!("{which:?} import base={base:#x}"));
                evidence.unevaluated(format!("{which:?} import:source and transfer prerequisites"));
            }
        });
    }

    pub(in crate::gpu::native_frame::images) fn import_planes(&mut self, io: &mut Io<'_>, t: &TargetSpec, planes: Vec<(u64, PlaneOf, Entry)>) -> Result<(), &'static str> {
        self.import_planes_with::<false>(io, t, planes, None, 0)
    }

    #[inline]
    pub(in crate::gpu::native_frame::images) fn import_planes_with<const MARK: bool>(&mut self, io: &mut Io<'_>, t: &TargetSpec, planes: Vec<(u64, PlaneOf, Entry)>,
        shadow: Option<&mut super::super::issue::allwhy::what_if::wifdraw::Visit<'_>>, part: u8) -> Result<(), &'static str> {
        use rdna::seal::{Evaluation, Provenance, RowKey};
        if MARK && let Some(visit) = shadow {
            let row = RowKey { family: "wifdraw", owner: "images/target_spec.rs::target_with_clear", check: "draw.target.import_planes",
                part: "color slot or depth plane", prerequisite: "applicable target bind descendant" };
            let result = if part == 8 && let Some(mut evaluation) = visit.evaluation(row, "depth_plane_import", "target_planes", Provenance::Exact {
                facts: "detached plane sources and the target device image",
            }, 0, "draw_target") {
                self.admit_import_planes(&mut evaluation, io, t, planes)
            } else {
                self.admit_import_planes(&mut Evaluation::off(), io, t, planes)
            };
            visit.named(super::target_spec::IMPORT, part, Outcome::Exact(result.is_ok()), Some(t.base), result.err().unwrap_or("-"));
            return result;
        }
        self.admit_import_planes(&mut Evaluation::off(), io, t, planes)
    }

    #[inline(always)]
    fn admit_import_planes<P: rdna::seal::EvaluationPolicy>(&mut self, evaluation: &mut rdna::seal::Evaluation<'_, P>,
        io: &mut Io<'_>, t: &TargetSpec, planes: Vec<(u64, PlaneOf, Entry)>,
    ) -> Result<(), &'static str> {
        let result = self.import_planes_inner(evaluation, io, t, planes);
        rdna::consume_decision!(P, evaluation, "draw.target.import_planes.admission", result)
    }

    fn import_planes_inner<P: rdna::seal::EvaluationPolicy>(&mut self, evaluation: &mut rdna::seal::Evaluation<'_, P>,
        io: &mut Io<'_>, t: &TargetSpec, planes: Vec<(u64, PlaneOf, Entry)>,
    ) -> Result<(), &'static str> {
        let mut rest = planes;
        while let Some((base, plane, mut old)) = rest.pop() {
            if plane == PlaneOf::StencilKept {
                // The lent depth image keeps its own stencil aspect: the colour copy of the plane is dropped, nothing is copied.
                self.bury(old);
                continue;
            }
            let written = self.wrote(base, &old);
            if !written {
                self.bury(old);
                continue;
            }
            if let Err(why) = self.import_plane(io, t, plane, &mut old) {
                // The depth image holds the save, not what the plane image held: it is not kept, and the images go back.
                rest.push((base, plane, old));
                return rdna::decide!(P, evaluation, "draw.target.import_planes.refused", Err(self.put_back_planes(rest, why)));
            }
            if let Some(new) = self.active.surfaces.get_mut(&t.base) {
                if plane == PlaneOf::Stencil {
                    // The aspect now holds the plane image's bytes, not the byte a whole-plane fill cleared it to.
                    new.stencil_fill = None;
                    new.stencil_absorbed = false;
                    new.stencil_served = None;
                }
                if !old.any_created_holes() && !old.incomplete && !old.stale {
                    if let Some(contents) = &mut new.depth_contents {
                        let aspect = if plane == PlaneOf::Stencil { vk::ImageAspectFlags::STENCIL } else { vk::ImageAspectFlags::DEPTH };
                        contents.clear((0, old.layers), aspect);
                    }
                }
                new.created_holes |= old.any_created_holes();
                new.native_made |= old.native_made;
                new.prior_shape_wrote |= old.prior_shape_wrote;
                new.stale |= old.stale;
                new.incomplete |= old.incomplete;
            }
            self.bury(old);
        }
        rdna::decide!(P, evaluation, "draw.target.import_planes.completed", Ok(()))
    }

    /// A shader store through a float T# (R32 over D32, R16_UNORM over D16) into the depth plane of the depth image held at the
    /// base: a native engine cannot store into a depth image (a depth format has no storage-image feature, Vulkan spec,
    /// "Format Features": `VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT` is not required of the depth formats), and an image of another
    /// format over the same memory reads it as undefined (Vulkan spec, "Memory Aliasing": the contents of aliased images of
    /// different formats are undefined). So the depth image gives its plane to a colour image of the T#: the bytes go over on
    /// the GPU, through a buffer, `vkCmdCopyImageToBuffer` of the depth aspect, a transfer barrier, `vkCmdCopyBufferToImage`
    /// into the colour image (Vulkan spec, "Depth/Stencil Aspect Copies": the depth aspect of D32_SFLOAT and of
    /// D32_SFLOAT_S8_UINT is packed 32-bit float, of D16_UNORM and D16_UNORM_S8_UINT 16-bit unorm; the texel sizes of the two
    /// planes are the same, checked here). A depth image with a stencil plane gives that plane as well, as the 8-bit colour
    /// image of the plane's memory that a read of the plane makes (`holds_stencil_plane`: R8_UINT, the target's size, the
    /// stencil plane's own swizzle mode): the stencil aspect is one byte a texel (Vulkan spec, "Depth/Stencil Aspect Copies",
    /// `VK_IMAGE_ASPECT_STENCIL_BIT` is 8-bit unsigned integer), copied the same way. The depth image goes to the graveyard,
    /// its flags and the ledger's rows of its writers carry to the colour images (the stencil plane's refused rows too); a
    /// later depth bind over these images takes the bytes back (`import_planes`, the same copies the other way, the depth
    /// image's stencil aspect from the 8-bit image). Levels: every level goes over, one copy region per level
    /// (`level_plane_regions`). Layers: the stencil plane's 8-bit image has the depth image's layers. A stencil plane that HTILE
    /// carries (`stencil_tiled`) is taken only with a depth image that is lent (`depth_lend.rs`, `StencilLend`: its bytes are a
    /// plane of memory of their own, Mesa `ac_init_gfx9_ds_surface`). Not taken, and named `surface_alias_mismatch`: a tiled stencil
    /// plane of an image that cannot be lent, one the image does not know the memory of, a stencil plane of an image of more than
    /// one level, a T# of another level count than the image, a base level over the T#'s, a T# with DCC, a volume or cube. Layers: an image with fewer layers than the T# names is made larger first (`grow`, the caller).
    /// Cost: once per swap, one device-local buffer of the plane's bytes per plane (8 MiB for 1920x1080 D32, 2 MiB for its
    /// stencil) and two transfer commands each, no CPU read and no upload (the colour images are cleared, not made from the
    /// save: the copy overwrites every texel); a frame that does not store into a depth plane pays nothing.
    /// See `depth_plane_to_colour`: a store into an HTILE-backed depth plane is refused while a fill of its HTILE or a refill of
    /// the plane is owed (`image_guest_bytes_compressed`); a plain plane passes. The store and the read-only survey ask this.
    pub(in crate::gpu::native_frame::images) fn check_htile_store(&self, base: u64, e: &Entry) -> Result<(), &'static str> {
        let Some(meta) = e.depth_layout.and_then(|d| d.htile_range()) else { return Ok(()) };
        // (The site is named in the trace line, `note_guest_compressed`: which of the two owed things refused.)
        let case = if self.refills.meta.find(meta.base, meta.base + meta.len) != metaclear::Found::None {
            Some("htile_store_fill_held")
        } else if self.refill_view_owed(base, (0, 0), (0, e.layers)) {
            Some("htile_store_refill_owed")
        } else {
            None
        };
        if let Some(case) = case {
            self.note_guest_compressed(case, meta.base, Some(GuestRange { base: meta.base, len: meta.len }));
            return Err(name::IMAGE_GUEST_BYTES_COMPRESSED);
        }
        Ok(())
    }

    pub(in crate::gpu::native_frame::images) fn depth_plane_to_colour(&mut self, io: &mut Io<'_>, s: &TextureSpec) -> Result<(), &'static str> {
        let base = s.t.base;
        let Some(e) = self.active.surfaces.get(&base) else { return Err(name::SURFACE_ALIAS) };
        let Some(texel) = depth_aspect_texel(e.format) else { return Err(name::SURFACE_ALIAS) };
        // (An image held in another format than the guest's does not hand its texels to a colour image as the guest's bytes.)
        if e.depth_layout.is_some_and(|d| d.conv != DepthConv::Exact) {
            return Err(name::SURFACE_ALIAS);
        }
        // Levels: every level of the depth image goes to the same level of the colour image (one copy region per level, `export_plane`),
        // so the T# must name them all from the base (Vulkan spec, VkBufferImageCopy: one `imageSubresource.mipLevel` a region).
        if e.made != Made::Depth
            || e.volume
            || e.levels != s.levels
            || s.base_level != 0
            || e.layers < s.layers
            || s.dcc
            || !(if e.samples == 1 { matches!(s.dim, Dim::D2 | Dim::D2Array) } else { matches!(s.dim, Dim::D2Msaa | Dim::D2MsaaArray) && s.samples == e.samples })
            || format_table::aspect_bytes(s.format, vk::ImageAspectFlags::COLOR) != Some(texel)
            || e.bound_writer == Some((self.contents.frame_no, self.contents.ledger.cmd))
        {
            return Err(name::SURFACE_ALIAS);
        }
        // The stencil plane of a depth-and-stencil image: its memory, when it is a plane of its own that another image does not hold.
        // Layers: the 8-bit image of the plane has the depth image's layers (the stencil plane's slices follow the depth plane's, one
        // stencil layer per depth layer: `DepthLayout::for_target`, one `PlaneLayout` of `layers` slices each). A stencil plane HTILE
        // tiles (`stencil_tiled`, TILE_STENCIL_DISABLE clear) is still a plane of memory of its own (`depth_lend.rs`), and goes only
        // with a depth image that is lent (the bind must find the stencil aspect again).
        let stencil_at: Option<u64> = if e.aspect.contains(vk::ImageAspectFlags::STENCIL) {
            match e.stencil {
                Some((sbase, _)) if sbase != base && (!e.stencil_tiled || self.lendable(e)) && e.levels == 1 && !self.active.surfaces.contains_key(&sbase) && self.contents.parked.get(&sbase).is_none_or(Vec::is_empty) => Some(sbase),
                _ => return Err(name::SURFACE_ALIAS),
            }
        } else {
            None
        };
        // A multisampled plane goes to its colour image sample for sample (`plane_msaa.rs`): the route of each plane is proved here, before anything
        // is taken, so a refusal changes nothing. One sample keeps the buffer route below, byte for byte.
        if e.samples != 1 {
            let offer = self.plane_msaa_offer();
            plane_msaa::route(offer, plane_msaa::Dir::Export, DsPlane::Depth, e.format, s.format, e.samples)?;
            if stencil_at.is_some() {
                plane_msaa::route(offer, plane_msaa::Dir::Export, DsPlane::Stencil, e.format, vk::Format::R8_UINT, e.samples)?;
            }
        }
        e.check_texture_plane(DsPlane::Depth, s, true)?;
        // An HTILE-backed plane (a store through a T# with no compression, `decide_texture_range`): the copy reads the native
        // depth aspect, which holds the guest's values only while no fill of the HTILE is owed (a fill no clear took leaves
        // the guest's tiles in a state the native image does not hold) and no refill of the plane is owed: the proof a
        // sampled read of the plane takes (`check_held_depth_texels`). Holes and refused writers carry to the colour image
        // below. Cost: one range lookup per swap of an HTILE-backed plane; a plain plane pays nothing.
        self.check_htile_store(base, e)?;
        if stencil_at.is_some() {
            e.checked_plane(DsPlane::Stencil, e.image, (0, 1), (0, e.layers))?;
        }
        let (layers, extent, stencil_sw, e_levels, e_samples) = (e.layers, (e.width, e.height), e.stencil_sw_mode, e.levels, e.samples);
        let Some(mut old_entry) = self.take_surface(base) else { return Err(name::SURFACE_ALIAS) };
        // The colour images are made by a clear, not from the save (`dcc_clear`): the copies overwrite every texel, so nothing of
        // the save is read, nothing is uploaded and no hole is named for the creation.
        let zero = vk::ClearColorValue { uint32: [0; 4] };
        let mut made: Vec<u64> = Vec::new();
        let mut fail = |this: &mut Self, old_entry: Entry, made: &[u64], why: &'static str| -> &'static str {
            for b in made {
                this.retire(*b);
            }
            this.surf_insert(base, old_entry);
            if let Some(sbase) = stencil_at {
                this.depth_bindings.stencil_of.insert(sbase, base);
            }
            why
        };
        if let Some(sbase) = stencil_at {
            let desc = SurfaceDesc { sw_mode: stencil_sw, format: 1, width: extent.0, height: extent.1, levels: 1, slices: layers, linear_pitch: None };
            let samples = e_samples;
            let layout = if samples > 1 { NativeLayout::for_game_msaa(&desc, samples) } else { NativeLayout::for_game(&desc) };
            let plan = Plan {
                base: sbase,
                format: vk::Format::R8_UINT,
                width: extent.0,
                height: extent.1,
                levels: 1,
                layers,
                sw_mode: stencil_sw,
                cube: false,
                volume: false,
                depth: 1,
                made: Made::Texture,
                slice_extent: slice_extent(&layout, &desc),
                layout,
                start_hole: None,
                stencil_hole: false,
                depth_layout: None,
                stencil_plane: None,
                view: None,
                dcc_saved: false,
                dcc_clear: Some(zero),
                skip_layers: 0,
                samples,
                locations: false,
            };
            let kept = self.keep_rows(sbase, layers);
            if let Err(why) = self.create_reshaped(io, plan, None) {
                return Err(fail(self, old_entry, &made, why));
            }
            self.restore_rows(sbase, kept);
            made.push(sbase);
        }
        let plan = Plan {
            base,
            format: s.format,
            width: s.t.width,
            height: s.t.height,
            levels: e_levels,
            layers,
            sw_mode: s.t.sw_mode,
            cube: false,
            volume: false,
            depth: s.depth,
            made: Made::Texture,
            layout: s.layout.clone(),
            slice_extent: slice_extent(&s.layout, &s.desc),
            start_hole: None,
            stencil_hole: false,
            depth_layout: None,
            stencil_plane: None,
            view: view_fill(s),
            dcc_saved: false,
            dcc_clear: Some(zero),
            skip_layers: 0,
            samples: s.samples,
            locations: false,
        };
        let kept = self.keep_rows(base, layers);
        if let Err(why) = self.create_reshaped(io, plan, None) {
            return Err(fail(self, old_entry, &made, why));
        }
        self.restore_rows(base, kept);
        made.push(base);
        if let Err(why) = self.export_plane(io, &mut old_entry, base, vk::ImageAspectFlags::DEPTH) {
            return Err(fail(self, old_entry, &made, why));
        }
        if let Some(sbase) = stencil_at {
            if let Err(why) = self.export_plane(io, &mut old_entry, sbase, vk::ImageAspectFlags::STENCIL) {
                return Err(fail(self, old_entry, &made, why));
            }
        }
        if let Some(new) = self.active.surfaces.get_mut(&base) {
            // The copy overwrote every texel of the plane: what the colour image holds, and what is unproven of it, is what the
            // depth image held (the clear that made the image is not its contents).
            new.created_holes = old_entry.any_created_holes();
            new.native_made |= old_entry.native_made;
            new.prior_shape_wrote |= old_entry.prior_shape_wrote;
            new.stale = old_entry.stale;
            new.incomplete |= old_entry.incomplete;
            new.pending = old_entry.pending.clone();
            new.carried = old_entry.carried.clone();
            new.touched = self.contents.frame_no;
        }
        if let Some(sbase) = stencil_at {
            // The stencil plane holds what the depth image's stencil aspect held: a hole where it was one, and every writer of the
            // depth image that was refused or skipped (the ledger does not tell the planes apart, so the plane is named for all of them).
            let refused = self.contents.ledger.refused.range((base, 0, 0)..=(base, u32::MAX, u32::MAX)).next().is_some();
            let hole = old_entry.any_created_holes() || old_entry.stencil_hole || old_entry.pending.iter().any(|n| n == name::TARGET_STENCIL);
            if refused {
                self.contents.ledger.refused.insert((sbase, 0, 0));
                self.contents.ledger.note_stencil(sbase, 0);
            }
            if let Some(new) = self.active.surfaces.get_mut(&sbase) {
                new.created_holes = hole;
                // The bytes are the image's, not the save's: the depth bind that follows takes them (`import_planes`).
                new.native_made = true;
                new.prior_shape_wrote |= old_entry.prior_shape_wrote;
                new.stale = old_entry.stale;
                new.incomplete |= old_entry.incomplete;
                new.touched = self.contents.frame_no;
            }
        }
        let stencil_lend = stencil_at.filter(|_| old_entry.stencil_tiled).and_then(|sb| old_entry.depth_layout.and_then(|d| d.stencil).map(|p| (sb, p.range())));
        self.lend_depth(base, old_entry);
        if let Some((sbase, range)) = stencil_lend {
            self.lend_stencil(base, sbase, range);
        }
        self.contents.grown += 1;
        let how = if e_samples > 1 { format!("sample for sample ({e_samples} samples)") } else { "through a buffer".to_owned() };
        self.fill_line(format!(
            "plane export of {base:#x}: depth plane {}x{} x{} copied {how} to a colour image{}",
            s.t.width,
            s.t.height,
            layers,
            stencil_at.map_or(String::new(), |b| format!(", stencil plane {b:#x} to an 8-bit colour image"))
        ));
        Ok(())
    }

    /// The copy of [`NativeImages::depth_plane_to_colour`]: the `aspect` (depth or stencil) of `old` into the colour image now held
    /// at `base`.
    fn export_plane(&mut self, io: &mut Io<'_>, old: &mut Entry, base: u64, aspect: vk::ImageAspectFlags) -> Result<(), &'static str> {
        depthcopy::scoped(io, |io| self.export_plane_in(io, old, base, aspect))
    }

    fn export_plane_in(&mut self, io: &mut Io<'_>, old: &mut Entry, base: u64, aspect: vk::ImageAspectFlags) -> Result<(), &'static str> {
        let Some(new) = self.active.surfaces.get(&base) else { return Err(name::IMAGE_CREATE) };
        // The plane goes through a buffer: Vulkan's buffer copies take a one-sample image only. A multisampled plane moves sample for
        // sample instead (`plane_msaa.rs`).
        if old.samples != new.samples {
            return Err(name::IMAGE_MSAA_COPY);
        }
        if old.samples > 1 {
            return self.export_plane_msaa(io, old, base, aspect);
        }
        let texel = format_table::aspect_bytes(old.format, aspect).ok_or(name::SURFACE_ALIAS)?;
        if format_table::aspect_bytes(new.format, vk::ImageAspectFlags::COLOR) != Some(texel) {
            return Err(name::SURFACE_ALIAS);
        }
        let texel = u64::from(texel);
        let (new_image, new_aspect) = (new.image, new.aspect);
        if new.levels != old.levels || new.layers != old.layers {
            return Err(name::SURFACE_ALIAS);
        }
        // One region per level; every layer of the plane, the stencil plane's too (one stencil layer per depth layer).
        let (spans, bytes) = level_plane_regions(old.width, old.height, old.levels, old.layers, texel);
        // The copy of the depth or stencil plane into the buffer is graphics-only work (VUID-vkCmdCopyImageToBuffer-commandBuffer-10216, and the copy back
        // VUID-vkCmdCopyBufferToImage-commandBuffer-07739): the offer first, the side batch right before the first use of the images.
        depthcopy::gate(&*io.rec)?;
        let c = self.device();
        let scratch = self.scratch_for(bytes).map_err(|e| {
            crate::warn!("native images: plane copy buffer {bytes} bytes: {e}");
            name::IMAGE_UPLOAD
        })?;
        depthcopy::open(&mut *io.rec)?;
        io.rec.image_use(old.image, old.aspect, Use::TransferSrc);
        io.rec.image_use(new_image, new_aspect, Use::TransferDst);
        let regions = |aspect_mask| -> Vec<vk::BufferImageCopy> { spans.iter().map(|&(level, offset, extent)| vk::BufferImageCopy::default()
            .buffer_offset(offset)
            .image_subresource(vk::ImageSubresourceLayers { aspect_mask, mip_level: level, base_array_layer: 0, layer_count: old.layers })
            .image_extent(extent)).collect() };
        let (out, back) = (regions(aspect), regions(vk::ImageAspectFlags::COLOR));
        let cmd = io.rec.cmd();
        let buffer = scratch.begin(&c.device, cmd);
        let barrier = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ);
        unsafe {
            c.device.cmd_copy_image_to_buffer(cmd, old.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buffer, &out);
            c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[barrier], &[], &[]);
            c.device.cmd_copy_buffer_to_image(cmd, buffer, new_image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &back);
        }
        Ok(())
    }

    fn import_plane(&mut self, io: &mut Io<'_>, t: &TargetSpec, plane: PlaneOf, old: &mut Entry) -> Result<(), &'static str> {
        depthcopy::scoped(io, |io| self.import_plane_in(io, t, plane, old))
    }

    fn import_plane_in(&mut self, io: &mut Io<'_>, t: &TargetSpec, plane: PlaneOf, old: &mut Entry) -> Result<(), &'static str> {
        let aspect = match plane {
            PlaneOf::Depth => vk::ImageAspectFlags::DEPTH,
            PlaneOf::Stencil => vk::ImageAspectFlags::STENCIL,
            PlaneOf::StencilKept => return Err(name::SURFACE_ALIAS),
        };
        if aspect == vk::ImageAspectFlags::DEPTH && t.conv != DepthConv::Exact {
            return Err(name::SURFACE_ALIAS);
        }
        let texel = format_table::aspect_bytes(t.format, aspect).ok_or(name::SURFACE_ALIAS)?;
        if format_table::aspect_bytes(old.format, vk::ImageAspectFlags::COLOR) != Some(texel) {
            return Err(name::SURFACE_ALIAS);
        }
        let texel = u64::from(texel);
        let Some(new) = self.active.surfaces.get(&t.base) else { return Err(name::IMAGE_CREATE) };
        if !new.aspect.contains(aspect) || old.levels != new.levels || old.layers > new.layers {
            return Err(name::SURFACE_ALIAS);
        }
        if old.samples != new.samples {
            return Err(name::IMAGE_MSAA_COPY);
        }
        if old.samples > 1 {
            return self.import_plane_msaa(io, t, plane, old);
        }
        // A proposed replacement clear can disappear during target creation.
        // Recording must independently guard the fallback buffer transfer.
        if plane == PlaneOf::Depth && t.format != vk::Format::D16_UNORM && !self.transfer_caps().depth_range_unrestricted {
            return Err(IMAGE_REFILL_DEPTH_RANGE);
        }
        let (new_image, new_aspect) = (new.image, new.aspect);
        let (spans, bytes) = level_plane_regions(old.width, old.height, old.levels, old.layers, texel);
        let c = self.device();
        depthcopy::gate(&*io.rec)?;
        let scratch = self.scratch_for(bytes).map_err(|e| {
            crate::warn!("native images: plane copy buffer {bytes} bytes: {e}");
            name::IMAGE_UPLOAD
        })?;
        depthcopy::open(&mut *io.rec)?;
        io.rec.image_use(old.image, vk::ImageAspectFlags::COLOR, Use::TransferSrc);
        io.rec.image_use(new_image, new_aspect, Use::TransferDst);
        let regions = |aspect_mask| -> Vec<vk::BufferImageCopy> { spans.iter().map(|&(level, offset, extent)| vk::BufferImageCopy::default()
            .buffer_offset(offset)
            .image_subresource(vk::ImageSubresourceLayers { aspect_mask, mip_level: level, base_array_layer: 0, layer_count: old.layers })
            .image_extent(extent)).collect() };
        let (out, back) = (regions(vk::ImageAspectFlags::COLOR), regions(aspect));
        let cmd = io.rec.cmd();
        let buffer = scratch.begin(&c.device, cmd);
        let barrier = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ);
        unsafe {
            c.device.cmd_copy_image_to_buffer(cmd, old.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buffer, &out);
            c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[barrier], &[], &[]);
            c.device.cmd_copy_buffer_to_image(cmd, buffer, new_image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &back);
        }
        self.fill_line(format!("plane import {aspect:?} of {:#x}: {:?} {}x{} x{} copied through a buffer ({} KiB)", t.base, old.format, old.width, old.height, old.layers, bytes >> 10));
        Ok(())
    }

    /// The multisample half of [`NativeImages::export_plane`]: the `aspect` of the multisampled depth image `old` into the multisampled colour image at
    /// `base`, sample for sample (`plane_msaa.rs`: the maintenance8 copy, else the sample pass). The route was proved by `depth_plane_to_colour`
    /// before anything was taken; it is read again here (a pure match). Cost: see `plane_msaa.rs`.
    fn export_plane_msaa(&mut self, io: &mut Io<'_>, old: &mut Entry, base: u64, aspect: vk::ImageAspectFlags) -> Result<(), &'static str> {
        let plane = if aspect == vk::ImageAspectFlags::STENCIL { DsPlane::Stencil } else { DsPlane::Depth };
        let offer = self.plane_msaa_offer();
        let Some(new) = self.active.surfaces.get_mut(&base) else { return Err(name::IMAGE_CREATE) };
        if new.levels != old.levels || new.layers != old.layers || new.samples != old.samples {
            return Err(name::SURFACE_ALIAS);
        }
        let route = plane_msaa::route(offer, plane_msaa::Dir::Export, plane, old.format, new.format, old.samples)?;
        let (depth, colour) = (plane_msaa::Side::of(old), plane_msaa::Side::of(new));
        match route {
            plane_msaa::Route::Copy => plane_msaa::record_copy(io.rec, plane_msaa::Dir::Export, plane, &depth, &colour),
            plane_msaa::Route::Pass { sample_rate, stencil_ref } => {
                let (src_views, dst_views) = Self::pass_views(old, new, base, plane, plane_msaa::Dir::Export)?;
                plane_msaa::record_pass(io.rec, &plane_msaa::Pass {
                    dir: plane_msaa::Dir::Export, plane, depth, colour, depth_format: old.format, colour_format: new.format, samples: old.samples,
                    sample_rate, stencil_ref, float32_exact: offer.float32_exact,
                    src_views: &src_views, dst_views: &dst_views, pattern: None,
                })
            }
        }
    }

    /// The multisample half of [`NativeImages::import_plane`]: the written colour image `old` into the `plane` of the depth image bound at `t.base`.
    /// The depth image's held sample pattern is checked as the depth restore checks it (`image_depth_sample_locations_unsupported` when none
    /// is held), and recorded as rendered where the plane was written by a draw.
    fn import_plane_msaa(&mut self, io: &mut Io<'_>, t: &TargetSpec, plane: PlaneOf, old: &mut Entry) -> Result<(), &'static str> {
        let which = match plane {
            PlaneOf::Depth => DsPlane::Depth,
            PlaneOf::Stencil => DsPlane::Stencil,
            PlaneOf::StencilKept => return Err(name::SURFACE_ALIAS),
        };
        let offer = self.plane_msaa_offer();
        let requested = self.depth_bindings.depth_pattern.map(|(pattern, _)| pattern);
        let Some(new) = self.active.surfaces.get_mut(&t.base) else { return Err(name::IMAGE_CREATE) };
        let route = plane_msaa::route(offer, plane_msaa::Dir::Import, which, new.format, old.format, new.samples)?;
        let pattern = super::depth_layout::depth_restore::selected_pattern(new, &*io.rec, requested)?;
        let (depth, colour) = (plane_msaa::Side::of(new), plane_msaa::Side::of(old));
        let aspect = if which == DsPlane::Stencil { vk::ImageAspectFlags::STENCIL } else { vk::ImageAspectFlags::DEPTH };
        match route {
            plane_msaa::Route::Copy => {
                plane_msaa::record_copy(io.rec, plane_msaa::Dir::Import, which, &depth, &colour)?;
                for layer in 0..old.layers {
                    io.rec.depth_image_rendered(new.image, super::depth_layout::depth_restore::subresource(layer), pattern, aspect);
                }
            }
            plane_msaa::Route::Pass { sample_rate, stencil_ref } => {
                let (src_views, dst_views) = Self::pass_views(old, new, t.base, which, plane_msaa::Dir::Import)?;
                plane_msaa::record_pass(io.rec, &plane_msaa::Pass {
                    dir: plane_msaa::Dir::Import, plane: which, depth, colour, depth_format: new.format, colour_format: old.format, samples: new.samples,
                    sample_rate, stencil_ref, float32_exact: offer.float32_exact,
                    src_views: &src_views, dst_views: &dst_views, pattern: Some((pattern, new.locations)),
                })?;
            }
        }
        self.fill_line(format!("plane import {aspect:?} of {:#x}: {:?} {}x{} x{} copied sample for sample ({} samples)", t.base, old.format, old.width, old.height, old.layers, old.samples));
        Ok(())
    }

    /// One 2D view of each layer of both images of a pass, through the entries' view caches: the source's sampled view (the plane's aspect for a depth
    /// image, colour for the colour image) and the destination's attachment view (colour, or the stencil aspect of the depth image).
    fn pass_views(old: &mut Entry, new: &mut Entry, base: u64, plane: DsPlane, dir: plane_msaa::Dir) -> Result<(Vec<vk::ImageView>, Vec<vk::ImageView>), &'static str> {
        let (depth, colour) = if dir == plane_msaa::Dir::Export { (old, new) } else { (new, old) };
        let aspect = if plane == DsPlane::Stencil { vk::ImageAspectFlags::STENCIL } else { vk::ImageAspectFlags::DEPTH };
        let key = |format: vk::Format, aspect: vk::ImageAspectFlags, layer: u32, purpose: Purpose| ViewKey {
            ty: vk::ImageViewType::TYPE_2D.as_raw(), format: format.as_raw(), aspect: aspect.as_raw(), comps: [0; 4], levels: (0, 1), layers: (layer, 1), purpose, min_lod: 0, slices: (0, 0),
        };
        let layers = depth.layers.min(colour.layers);
        let mut src = Vec::with_capacity(layers as usize);
        let mut dst = Vec::with_capacity(layers as usize);
        for layer in 0..layers {
            if dir == plane_msaa::Dir::Export {
                src.push(NativeImages::<NoDiag>::view_in(depth, base, key(depth.format, aspect, layer, Purpose::Sampled))?);
                dst.push(NativeImages::<NoDiag>::view_in(colour, base, key(colour.format, vk::ImageAspectFlags::COLOR, layer, Purpose::Color))?);
            } else {
                src.push(NativeImages::<NoDiag>::view_in(colour, base, key(colour.format, vk::ImageAspectFlags::COLOR, layer, Purpose::Sampled))?);
                dst.push(NativeImages::<NoDiag>::view_in(depth, base, key(depth.format, aspect, layer, Purpose::Depth))?);
            }
        }
        Ok((src, dst))
    }

    /// The image at `base` made larger: the same base, format, size and level count with `layers` layers (a later slice's
    /// bind, or a read of the whole array, named more layers than the image the first bind made). A native engine
    /// makes one 2D-array image and renders each slice through a layer view; the registers of a bind carry no array
    /// size, so the image grows when a later bind or read names more.
    ///
    /// The new image is made as the first was (its layers from the save or the hole pattern, its holes named), and the
    /// old layers are copied into it on the GPU with `vkCmdCopyImage`, outside a rendering instance (the caller ended
    /// the group). Vulkan spec, VUID-vkCmdCopyImage-srcImage-01548: the source and destination formats are the same,
    /// so they are size-compatible, and `aspectMask` of both is the old image's own aspects. The old image goes to the
    /// graveyard. The surface's holes are the union of both images' (its new layers' start holes stay named), its other
    /// flags carry over, and the write ledger (by base, level and layer) is kept: a layer nothing wrote stays unproven.
    /// Cost: once per surface and growth; a carried frame pays nothing.
    pub(in crate::gpu::native_frame::images) fn grow(&mut self, io: &mut Io<'_>, base: u64, layers: u32) -> Result<(), &'static str> {
        self.regrow(io, base, layers, false)
    }

    /// A CUBE or CUBE_ARRAY view of the depth image held at `base` needs an image made with `VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT`
    /// (VUID-VkImageViewCreateInfo-image-01003), and create flags cannot be added to a live image. A square depth image of six
    /// layers or more is made with the flag where the device offers its format and usage with it (`createinfo::cube_shape`,
    /// `create_spec`; so is the image `grow` makes of a smaller one). One made without it (made before the offer was asked, or by
    /// a route that did not ask) is made again once, as `grow` makes it, when the device offers the flag. The device not offering
    /// it is the named refusal `image_cube_compatible_unsupported` (and the fill line `depth_cube_not_offered`); a multisampled
    /// image (VUID-VkImageCreateInfo-samples-02257) or a non-square one is `texture_depth_cube_multisampled` / `_shape`.
    /// Cost: nothing for an image that carries the flag; one device offer query per (format, usage), kept, and one recreate with
    /// a copy of the held layers (`grow`) for an image that lacks it; never per frame.
    pub(in crate::gpu::native_frame::images) fn depth_make_cube_compatible(&mut self, io: &mut Io<'_>, base: u64) -> Result<(), &'static str> {
        let Some(e) = self.active.surfaces.get(&base) else { return Ok(()) };
        if e.made != Made::Depth || e.cube_ok {
            return Ok(());
        }
        if e.samples > 1 {
            return Err(name::TEXTURE_DEPTH_CUBE_MSAA);
        }
        if e.width != e.height || e.layers < 6 {
            return Err(name::TEXTURE_DEPTH_CUBE_SHAPE);
        }
        let req = Request { format: e.format, volume: false, cube: false, width: e.width, height: e.height, depth: 1, levels: e.levels, layers: e.layers, target: false };
        let offered = self.create_spec(&req)?.cube_ok;
        self.depth_cube_regrow(io, base, offered)
    }

    /// The decision half of `depth_make_cube_compatible`, with the device's answer (`offered`) passed in.
    pub(in crate::gpu::native_frame::images) fn depth_cube_regrow(&mut self, io: &mut Io<'_>, base: u64, offered: bool) -> Result<(), &'static str> {
        let Some(e) = self.active.surfaces.get(&base) else { return Ok(()) };
        let (layers, format) = (e.layers, e.format);
        if !offered {
            self.fill_line(format!("{}: {:#x} {:?} x{} made without CUBE_COMPATIBLE", name::DEPTH_CUBE_NOT_OFFERED, base, format, layers));
            return Err(name::IMAGE_CUBE_UNSUPPORTED);
        }
        self.grow(io, base, layers)?;
        if self.active.surfaces.get(&base).is_some_and(|e| e.cube_ok) { Ok(()) } else { Err(name::IMAGE_CUBE_UNSUPPORTED) }
    }

    /// `grow`, and with `locations` the new image is a multisampled depth image made with `SAMPLE_LOCATIONS_COMPATIBLE_DEPTH_BIT_EXT` (`msaaimg::create_flags`)
    /// whatever the old one was: Vulkan has no way to add that flag to a live image. The
    /// recorder preserves the source layout and carries each copied subresource's history.
    pub(in crate::gpu::native_frame::images) fn regrow(&mut self, io: &mut Io<'_>, base: u64, layers: u32, locations: bool) -> Result<(), &'static str> {
        self.regrow_with(io, base, layers, locations, false)
    }

    /// The volume a texture made (`TYPE_3D`, no colour attachment usage, no `2D_ARRAY_COMPATIBLE`) made again as a colour target's image (`Request::target`):
    /// the same slices and levels, copied on the GPU (`vkCmdCopyImage` of the 3D image, the whole extent), once per surface. Cost: one image and one
    /// copy, the first time a volume the game sampled is rendered to.
    pub(in crate::gpu::native_frame::images) fn regrow_volume_target(&mut self, io: &mut Io<'_>, base: u64) -> Result<(), &'static str> {
        self.regrow_with(io, base, 1, false, true)
    }

    /// `regrow_inner` with the copy of a multisample depth image as one scope of graphics-only work: on a live compute queue it is recorded in a
    /// graphics side batch (`submit::side`) that closes here. Any other regrow opens no scope.
    fn regrow_with(&mut self, io: &mut Io<'_>, base: u64, layers: u32, locations: bool, volume_target: bool) -> Result<(), &'static str> {
        let scoped = self.active.surfaces.get(&base).is_some_and(|e| e.samples > 1 && e.aspect.contains(vk::ImageAspectFlags::DEPTH));
        if !scoped {
            return self.regrow_inner(io, base, layers, locations, volume_target);
        }
        io.rec.side_scope_begin();
        let grown = self.regrow_inner(io, base, layers, locations, volume_target);
        let closed = io.rec.side_scope_end();
        grown.and(closed)
    }

    /// Preserve the current producers when an attachment bind grows a depth
    /// array. The old registration remains readable until the copy publishes.
    fn record_depth_growth(
        &mut self, io: &mut Io<'_>, base: u64, old: &Entry, image: vk::Image,
    ) -> Result<bool, &'static str> {
        let Some(at) = self.initialization_at else { return Ok(false) };
        if old.aspect != vk::ImageAspectFlags::DEPTH || old.levels != 1 || old.samples != 1
            || old.sparse.is_some() || old.dense.is_some() || !io.rec.graphics_queue()
        {
            return Ok(false);
        }
        let Some((id, surface)) = self.contents.ledger.history.registered_surface(old.image, old.aspect) else {
            return Ok(false);
        };
        let layout = self.image_content_history().layout(id, old.aspect)?;
        let Some(bytes) = depth_layer_window(layout, 0, 0, old.layers) else { return Ok(false) };
        let span = Span { base, lo: 0, hi: 0, first: 0, count: old.layers };
        let source = Region {
            resource: history::Resource::Image { id, surface, span }, bytes, rect: None, z: None, samples: None,
        };
        let ordinal = io.rec.begin_texture_lifetime(at)?;
        let mut writes = Vec::new();
        let result = (|| {
            let op = io.rec.write_claims()?.operation(at, ordinal)?;
            let access = history::Access::Gpu { op, usage: Use::TransferSrc };
            let Ok(backing) = self.resource_backing(io.arena, Region { resource: history::Resource::Host, ..source })
            else { return Ok(false) };
            self.refresh_parked_depth_sources(id, surface, span, &backing)?;
            if DepthArrayRestore::plan(self.image_content_history(), source, &backing, source, access, false, true).is_err() {
                // The existing growth path can carry holes and partial
                // attachments. That path supplies no new history receipts.
                return Ok(false);
            }
            let key = ViewKey {
                ty: vk::ImageViewType::TYPE_2D_ARRAY.as_raw(), format: old.format.as_raw(),
                aspect: old.aspect.as_raw(), comps: [0; 4], levels: (0, 1), layers: (0, old.layers),
                min_lod: 0, slices: (0, 0), purpose: Purpose::Depth,
            };
            let view = self.view(base, key)?;
            let target = self.register_bound_surface_related(Surface { image, view, ..surface }, Some(id))?;
            let target_id = self.image_content_history().identity(target)?;
            let target = Region { resource: history::Resource::Image { id: target_id, surface: target, span }, ..source };
            let plan = DepthArrayRestore::plan(self.image_content_history(), source, &backing, target, access, false, true)?;
            self.record_depth_array_restore_receipts(io, op, &plan, &backing, &mut writes)?;
            Ok(true)
        })();
        let ended = io.rec.finish_texture_lifetime(false);
        let copied = result.and_then(|copied| ended.map(|()| copied))?;
        if copied {
            self.initialization_sources.push(old.image);
            self.initialization_writes.push(writes);
        }
        Ok(copied)
    }

    fn regrow_inner(&mut self, io: &mut Io<'_>, base: u64, layers: u32, locations: bool, volume_target: bool) -> Result<(), &'static str> {
        if self.active.surfaces.get(&base).is_some_and(|e| e.bound_writer == Some((self.contents.frame_no, self.contents.ledger.cmd))) {
            return Err(name::SURFACE_ALIAS);
        }
        let multisampled_depth = self.active.surfaces.get(&base).is_some_and(|e| e.samples > 1 && e.aspect.contains(vk::ImageAspectFlags::DEPTH));
        // VUID-vkCmdCopyImage-commandBuffer-12449: a depth/stencil copy on a queue without
        // graphics support requires both images to have VK_SAMPLE_COUNT_1_BIT.
        // A live compute queue on a device that offers graphics side batches records it in one (below, `graphics_work`); the refusal stays where
        // the device offers none.
        if multisampled_depth && !io.rec.graphics_work_offered() {
            return Err(name::IMAGE_MSAA_COPY);
        }
        // (Another live queue's call may hold the old image: the copy below is recorded through `image_use`, which makes this queue wait on
        // the GPU for every other queue's recorded last use of it; the old image is then buried, and a use of it by that call after the
        // reshape is refused by name, `surface_used_after_reshape`, never sent to an image no one reads.)
        let depth_layout = self.preflight_growth(base, layers, locations, io.rec)?;
        let feedback_remake = self.active.surfaces.get(&base).is_some_and(|e| e.feedback == Feedback::Asked);
        let Some(old) = self.surf_remove(&base) else { return Ok(()) };
        // The copied layers hold what the old image held, so their ledger stays what it was: a clear `create` makes of
        // the new image records every layer, the copied ones too, and would drop a refused writer of one of them.
        let old_layers = old.layers;
        let kept = self.keep_rows(base, old_layers);
        let rollback = self.keep_rows(base, u32::MAX);
        // The grown image's layers are made as a target's are (`target`): a colour or depth target the save holds whole at this size
        // (every layer, plain values: no DCC or HTILE byte is decoded) takes the saved texels, and the old layers are copied over them
        // below, so the layers the earlier image held keep what it held and the new ones start as the old core's image did.
        let no_fill = old.layout.as_ref().is_ok_and(|l| self.fill_over(base, base + l.slice_size * layers as u64).is_none());
        let dcc_saved = no_fill
            && match old.made {
                Made::Depth => false,
                Made::Color => saved_whole(io.arena, Made::Color, true, base, old.format, old.width, old.height, layers, 1, 1).is_some(),
                Made::Texture => false,
            };
        let plan = Plan {
            base,
            format: old.format,
            width: old.width,
            height: old.height,
            levels: old.levels,
            layers,
            sw_mode: old.sw_mode,
            cube: false,
            // (A volume is made again as a volume: its depth and its one layer. Only a texture's volume is made again, as a target's.)
            volume: old.volume,
            depth: old.depth,
            made: if volume_target { Made::Color } else { old.made },
            layout: old.layout.clone(),
            slice_extent: old.slice_extent,
            start_hole: old.grow_start_hole(dcc_saved),
            // A new layer's stencil was not cleared by the fill: it stays a named hole.
            stencil_hole: old.stencil_hole || (old.stencil.is_some() && layers > old_layers),
            depth_layout,
            stencil_plane: depth_layout.and_then(|d| d.stencil).map(|p| (p.range().base, p.sw_mode())),
            view: None,
            dcc_saved,
            dcc_clear: None,
            skip_layers: old_layers.min(layers),
            samples: old.samples,
            locations: locations || old.locations,
        };
        let pattern = self.depth_bindings.depth_pattern;
        if plan.locations && pattern.is_none() {
            self.depth_bindings.depth_pattern = io.rec.depth_image_initial(old.image).map(|p| (p, false));
        }
        // A larger image over a sparse one carries its units' state: the old layers' binds are what they are (`sparse::make::carry_units`).
        self.sparse.carry = self.sparse_units_of(old.sparse);
        // A feedback remake (`Feedback::Asked`) or an image that already has the loop's usage is made with it (`build_with_target`).
        self.active.feedback_maker = matches!(old.feedback, Feedback::Asked | Feedback::Made);
        let made = self.create(io, plan);
        self.active.feedback_maker = false;
        self.sparse.carry = None;
        self.depth_bindings.depth_pattern = pattern;
        if let Err(e) = made {
            self.surf_insert(base, old);
            return Err(e);
        }
        let Some(new) = self.active.surfaces.get(&base) else { return Err(name::IMAGE_CREATE) };
        let image = new.image;
        let new_aspect = new.aspect;
        let proved_copy = self.record_depth_growth(io, base, &old, image);
        let copied = issue::barrier::Subresources { mip: 0, levels: old.levels, layer: 0, layers: old.layers };
        // The multisample depth copy is graphics-only work: the side batch (if the queue needs one) opens before the images are used, and closes below.
        let copy = proved_copy.and_then(|recorded| {
            if recorded { return Ok(()) }
            let graphics = !multisampled_depth || io.rec.graphics_work();
            io.rec.image_use(old.image, old.aspect, Use::TransferSrc);
            if multisampled_depth {
                io.rec.image_initialize(image, new_aspect, issue::barrier::Initialize { range: copied, aspects: old.aspect });
            } else {
                io.rec.image_use(image, new_aspect, Use::TransferDst);
            }
            let regions = if old.volume { volume_copy_regions(old.aspect, old.levels, old.width, old.height, old.depth) } else { grow_copy_regions(old.aspect, old.levels, old.layers, old.width, old.height) };
            let cmd = io.rec.cmd();
            if let Some(why) = io.rec.failed().or_else(|| (cmd == vk::CommandBuffer::null() || !graphics).then_some(name::IMAGE_MSAA_COPY)) {
                return Err(why);
            }
            unsafe { self.device().device.cmd_copy_image(cmd, old.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &regions) };
            if multisampled_depth {
                io.rec.depth_image_copied(old.image, image, copied);
            }
            Ok(())
        });
        if let Err(why) = copy {
            if let Some(failed) = self.surf_insert(base, old) {
                self.bury(failed);
            }
            self.restore_rows(base, rollback);
            self.link_overlaps(base);
            return Err(why);
        }
        self.restore_rows(base, kept);
        let new = self.active.surfaces.get_mut(&base).expect("created image is still held");
        new.prior_shape_wrote = old.prior_shape_wrote;
        let global_gap = old.unscoped_arena_gap() || new.unscoped_arena_gap();
        for n in &old.pending {
            if !new.pending.contains(n) {
                new.pending.push(n.clone());
            }
        }
        for n in &old.carried {
            if !new.carried.contains(n) {
                new.carried.push(n.clone());
            }
        }
        // The image grown keeps the holes of its old bytes not yet named (they are the same bytes' holes).
        for n in &old.deferred {
            if !new.deferred.contains(n) {
                new.deferred.push(n.clone());
            }
        }
        new.created_holes |= old.any_created_holes();
        // The copied layers keep what they held, the device's value for a non-resident region among it (`Entry::device_value`).
        if !old.device_value.is_empty() {
            let kept = old.device_value.iter().flat_map(|&(a, b)| a..b).chain(new.device_value.iter().flat_map(|&(a, b)| a..b));
            new.device_value = crate::gpu::native_frame::images::ledger::runs_of(kept);
        }
        new.native_made = old.native_made;
        new.stale = old.stale;
        new.incomplete = old.incomplete;
        new.keep_compression_of(&old);
        if let Some(prior) = old.depth_contents.as_deref() {
            new.depth_contents.get_or_insert_with(Default::default).extend(prior);
        }
        if let Some(contents) = &mut new.depth_contents {
            contents.restore_gap_only = !global_gap && new.pending.iter().any(|n| n == hole::ARENA_GAP);
        }
        if layers == old_layers {
            new.stencil_hole = old.stencil_hole;
            new.stencil_fill = old.stencil_fill;
            new.stencil_absorbed = old.stencil_absorbed;
            new.stencil_served = old.stencil_served;
        }
        new.touched = self.contents.frame_no;
        let image = new.image;
        let (from, to, bytes) = (old.layers, layers, old.range.map_or(0, |(_, l)| l));
        let old_image = old.image;
        self.contents.ledger.diagnostics.record(|out| out.copy_initial_contents(old_image, image, &old.deferred));
        self.bury(old);
        self.contents.grown += 1;
        self.refill_carry_growth(base, old_image, image);
        let feedback = self.active.surfaces.get(&base).map(|e| e.feedback);
        self.fill_line(if feedback_remake && from == to {
            format!("remake surface {base:#x}: {from} layers for the attachment feedback loop ({feedback:?}), {} MiB copied on the GPU", bytes >> 20)
        } else if locations && from == to {
            format!("remake surface {base:#x}: {from} layers with the sample locations flag, {} MiB copied on the GPU", bytes >> 20)
        } else {
            format!("grow surface {base:#x}: {from} -> {to} layers, {} MiB copied on the GPU", bytes >> 20)
        });
        Ok(())
    }

    /// A fill of the metadata a target binds was found and could not be turned into a clear (`why`): the game fast-cleared
    /// some or all of the image's tiles to a state native has no value for, so the contents the image holds (made from the
    /// save, or carried from an earlier frame) are no longer what the game's image holds. The image is named `why` for
    /// the draws that read it, unless its metadata start hole already names it.
    pub(in crate::gpu::native_frame::images) fn meta_unresolved(&mut self, base: u64, why: &'static str) {
        let Some(e) = self.active.surfaces.get_mut(&base) else { return };
        if e.pending.iter().any(|n| n == name::TARGET_HTILE || n == name::TARGET_DCC || n == why) {
            return;
        }
        e.pending.push(why.to_string());
        e.created_holes = true;
        self.contents.ledger.log_removal(base, format!("meta_unresolved {why}: created_holes now true"));
    }

    /// A colour target bound with CMASK or FMASK planes present (`colorproof::aux_planes`): a fill proven earlier over a plane is a fast
    /// clear or a re-init of the card's tile and fragment state. The extents are addrlib's (`metaclear::cmask_size`, `fmask_size`), so a
    /// fill is looked up over the plane's own bytes and a fill above or below it (a DCC fill, say) is kept. The fast clear of a target with
    /// no DCC is the CMASK's colour clear to the clear registers and is taken by the clear job (`color_clear_meta`, `plan_color_clear`: AMD's
    /// drivers write the all zero word for it, Mesa `radv_get_cmask_fast_clear_value`); this takes the fills of every other plane or state:
    /// - the CMASK of a target with DCC (its fast clear is the DCC's, written `CMASK_MSAA_FMASK_CLEAR_0_COLOR_EXPANDED` beside it, and the clear
    ///   registers' word with DCC is illegal, Mesa `ac_descriptors.h`): the "expanded" and "FMASK uncompressed" codes leave the colours as they
    ///   are in memory, no change; "FMASK cleared to 0" (every logical sample reads physical sample 0) is no change when the DCC's own fill is pending
    ///   beside it (the DCC clear makes every sample the one colour), else the samples are gathered from sample 0 over the pixels of the blocks the
    ///   fill holds (`samplemap.rs`); any other code is named (`metaclear::cmask_state`);
    /// - every FMASK fill: the identity map of the sample count means each sample holds its own colour, no change; any other map
    ///   (`metaclear::fmask_map`) gathers the samples through it over the pixels of the blocks the fill holds (`samplemap.rs`).
    /// The names: `target_cmask_fmask_fill_unmodeled`, `target_cmask_code_unnamed`, `target_fmask_code_unnamed`, `target_meta_fill_partial` for a fill that
    /// starts or ends inside a block, and the extent's own name for a plane whose extent is not proven (a fill of it is taken from the base on and names the
    /// image). The gathers are returned: the caller records them (`record_sample_gathers`). A plane no fill reaches, or no pending fill, changes nothing.
    /// Cost: two ordered-list lookups per bound slot with a plane, only when a fill is pending; no device work here.
    pub(in crate::gpu::native_frame::images) fn meta_aux_pending(&mut self, regs: &Regs, slot: u32, t: &TargetSpec) -> Vec<SampleGather> {
        let [cmask, fmask] = colorproof::aux_planes(regs, slot);
        let mut gathers = Vec::new();
        if let Some(base) = cmask.filter(|base| *base != 0).filter(|_| dcc_on(regs, slot)) {
            let (lo, hi) = dcc_bind(regs, slot, t).void_range();
            let beside_dcc = self.refills.meta.find(lo, hi) != metaclear::Found::None;
            let geometry = cmask_geometry_of(regs, slot, t);
            self.aux_plane_fill(t, AuxPlane::Cmask { beside_dcc }, base, cmask_bind(regs, slot, t).size, geometry, &mut gathers);
        }
        if let Some(base) = fmask.filter(|base| *base != 0) {
            let a3 = ctx_reg(regs, 0x28EE0 + 4 * slot);
            let geometry = if t.samples < 2 { Err(metaclear::name::EXTENT_UNPROVEN) } else {
                metaclear::fmask_geometry(t.width, t.height, t.samples, t.samples, (a3 >> 19) & 0x1F, (a3 >> 24) & 3, a3 & (1 << 13) != 0)
            };
            self.aux_plane_fill(t, AuxPlane::Fmask, base, fmask_extent(regs, slot, t).1, geometry, &mut gathers);
        }
        gathers
    }

    /// One plane's pending fills (`meta_aux_pending`): each piece judged by its word, all taken, each piece that changes the image either gathered (pushed to
    /// `gathers`) or named.
    #[allow(clippy::too_many_arguments)]
    fn aux_plane_fill(&mut self, t: &TargetSpec, plane: AuxPlane, base: u64, size: Result<u64, &'static str>, geometry: Result<metaclear::MetaGeometry, &'static str>,
        gathers: &mut Vec<SampleGather>) {
        let what = if matches!(plane, AuxPlane::Fmask) { "fmask" } else { "cmask" };
        // The plane's blocks start at its origin; the pipe xor of its base is in the low bits (`metaclear::plane_origin`). A base whose low bits are no xor addrlib can make is named for each piece.
        let (origin, xor_bytes, origin_why) = match &geometry {
            Ok(g) => match metaclear::plane_origin(base, g, matches!(plane, AuxPlane::Fmask)) {
                Ok((origin, xor)) => (origin, xor, None),
                Err(why) => (base, 0, Some(why)),
            },
            Err(_) => (base, 0, None),
        };
        let (lo, hi) = (origin, size.map_or(u64::MAX, |size| origin.saturating_add(size)));
        let pieces = self.refills.meta.runs(lo, hi);
        let Some(first) = pieces.first().copied() else { return };
        self.refills.meta.take(lo, hi);
        if let Some(watch) = &mut self.refills.refill.watch {
            watch.push(RefillUse::ColorMeta { lo: first.lo, hi: pieces.last().map_or(first.hi, |p| p.hi) });
        }
        // A plane with no proven extent: the fill is taken from the base on and names the image; its words are not read.
        if let Err(why) = size {
            self.fill_line(format!("meta fill #{} {what} {base:#x} word {:#010x}: target {:#x} {:?} not cleared ({why})", first.index, first.word, t.base, t.format));
            self.meta_unresolved(t.base, why);
            return;
        }
        for f in pieces {
            let (rlo, rhi) = (f.lo - origin, f.hi - origin);
            let verdict: Result<PieceVerdict, &'static str> = if let Some(why) = origin_why { Err(why) } else { match plane {
                // Every byte of the word is its own map (`fmask_lane_maps`), placed on its pixels by the FMASK's own swizzle pattern.
                AuxPlane::Fmask => metaclear::fmask_gathers(&geometry, t.layers, t.width, t.height, t.samples, rlo, rhi, f.word, xor_bytes).map(|gs| {
                    if gs.is_empty() {
                        // Every lane is the identity map, or no pixel of the picture lies on the bytes the piece covers (the block's padding).
                        let identity = metaclear::fmask_lane_maps(f.word, t.samples).is_ok_and(|lanes| lanes.iter().all(|m| m.is_identity()));
                        PieceVerdict::Unchanged(if identity { "identity map" } else { "no pixel of the picture" })
                    } else {
                        PieceVerdict::Gather(gs.into_iter().map(|g| (g.map, g.step, g.rects)).collect())
                    }
                }),
                // Every nibble of the word is a tile's state (`cmask_plan`): the clear registers' fast clear is illegal beside DCC (Mesa `ac_descriptors.h`), "FMASK cleared to 0" is a
                // gather from sample 0 without a DCC clear beside it.
                AuxPlane::Cmask { beside_dcc } => metaclear::cmask_plan(&geometry, t.layers, t.width, t.height, t.samples, rlo, rhi, f.word, beside_dcc, xor_bytes).map(|plan| {
                    if plan.gather0.is_empty() {
                        PieceVerdict::Unchanged(cmask_unchanged_means(f.word, t.samples, beside_dcc))
                    } else {
                        PieceVerdict::Gather(vec![(metaclear::SampleMap::zero(t.samples), 1, plan.gather0)])
                    }
                }),
            } };
            match verdict {
                Ok(PieceVerdict::Unchanged(means)) => self.fill_line(format!("meta fill #{} {what} {:#x}+{:#x} word {:#010x}: target {:#x} {:?} unchanged ({means})", f.index, f.lo, f.hi - f.lo, f.word, t.base, t.format)),
                Ok(PieceVerdict::Gather(parts)) => {
                    for (map, step, rects) in parts {
                        gathers.push(SampleGather { fill: f, plane: what, map, step, rects });
                    }
                }
                Err(why) => {
                    self.fill_line(format!("meta fill #{} {what} {:#x}+{:#x} word {:#010x}: target {:#x} {:?} not cleared ({why})", f.index, f.lo, f.hi - f.lo, f.word, t.base, t.format));
                    self.meta_unresolved(t.base, why);
                }
            }
        }
    }

    /// The pieces of a CMASK plane's pending fills (a target with no DCC) that are no clear of the colour: the states that leave the colours as they are
    /// (`CmaskState::Uncompressed`) are taken, no change, and "FMASK cleared to 0" (`Fmask0ColorExpanded`, no clear beside it) is taken and returned as
    /// the gather of every sample from sample 0. The pieces left are the clear job's (`plan_color_clear`) or a named hole. A piece the plane's blocks cannot
    /// place (it starts or ends inside a block) is named. Cost: one ordered-list lookup, only when a fill is pending; no device work here.
    pub(in crate::gpu::native_frame::images) fn meta_cmask_unchanged(&mut self, regs: &Regs, slot: u32, t: &TargetSpec, m: &MetaBind) -> Vec<SampleGather> {
        let mut gathers = Vec::new();
        let MetaKind::Cmask { samples, .. } = m.kind else { return gathers };
        let (lo, hi) = m.void_range();
        let geometry = cmask_geometry_of(regs, slot, t);
        // The blocks start at the origin of the base; its pipe xor is in the low bits (`metaclear::plane_origin`). A base no xor makes is named by the clear job (the piece is left to it).
        let Ok((origin, xor_bytes)) = geometry.as_ref().map_or(Ok((m.origin(), 0)), |g| metaclear::plane_origin(m.base, g, false)) else { return gathers };
        for f in self.refills.meta.runs(lo, hi) {
            let state = metaclear::cmask_state(f.word, samples);
            let uniform = !matches!(state, Err(metaclear::name::CMASK_FMASK_FILL_UNMODELED));
            // A word whose nibbles differ is judged tile by tile: the piece is taken here only when none of its tiles is a clear (the clear job takes the others).
            let mixed = if uniform { None } else {
                match metaclear::cmask_plan(&geometry, t.layers, t.width, t.height, samples, f.lo - origin, f.hi - origin, f.word, false, xor_bytes) {
                    Ok(plan) if plan.clear.is_empty() => Some(plan),
                    _ => continue,
                }
            };
            let gather = mixed.as_ref().map_or_else(|| matches!(state, Ok(metaclear::CmaskState::Fmask0ColorExpanded)), |p| !p.gather0.is_empty());
            if mixed.is_none() && !gather && !matches!(state, Ok(metaclear::CmaskState::Uncompressed { .. })) {
                continue;
            }
            // The geometry the tiles are placed with; a piece it cannot place keeps its name and the image is named.
            let placed = match mixed {
                Some(plan) => Ok(plan.gather0),
                None if gather => metaclear::cmask_plan(&geometry, t.layers, t.width, t.height, samples, f.lo - origin, f.hi - origin, f.word, false, xor_bytes).map(|p| p.gather0),
                None => Ok(Vec::new()),
            };
            self.refills.meta.take(f.lo, f.hi);
            if let Some(watch) = &mut self.refills.refill.watch {
                watch.push(RefillUse::ColorMeta { lo: f.lo, hi: f.hi });
            }
            match placed {
                Ok(_) if !gather => self.fill_line(format!("meta fill #{} cmask {:#x}+{:#x} word {:#010x}: target {:#x} {:?} unchanged ({})", f.index, f.lo, f.hi - f.lo, f.word, t.base, t.format,
                    cmask_unchanged_means(f.word, samples, false))),
                Ok(rects) => gathers.push(SampleGather { fill: f, plane: "cmask", map: metaclear::SampleMap::zero(t.samples), step: 1, rects }),
                Err(why) => {
                    self.fill_line(format!("meta fill #{} cmask {:#x}+{:#x} word {:#010x}: target {:#x} {:?} not cleared ({why})", f.index, f.lo, f.hi - f.lo, f.word, t.base, t.format));
                    self.meta_unresolved(t.base, why);
                }
            }
        }
        gathers
    }

    /// A target bound its DCC or HTILE: a fill of exactly that metadata, proven earlier and not yet taken by a target,
    /// is a clear of the whole image to the value its word means (`metaclear.rs`), recorded before the draw as a Vulkan
    /// clear of this image. The target's start hole for the metadata is gone and the surface counts as written. Any
    /// refusal is a line of the frame's text and leaves the surface as it was.
    pub(in crate::gpu::native_frame::images) fn meta_clear(&mut self, io: &mut Io<'_>, t: &TargetSpec, m: MetaBind) -> Result<(), &'static str> {
        let what = match m.kind {
            MetaKind::Dcc { .. } => "dcc",
            MetaKind::Cmask { .. } => "cmask",
            MetaKind::Htile { .. } => "htile",
        };
        let Ok(size) = m.size else {
            // An unbounded metadata write can spoil later pending fills. Its base still bounds it from below.
            let found = self.refills.meta.find(m.base, u64::MAX);
            if let (metaclear::Found::Whole(f) | metaclear::Found::Partial(f), Err(why)) = (found, m.size) {
                let (lo, hi) = m.void_range();
                self.refills.meta.take(lo, hi);
                self.fill_line(format!("meta fill #{} {what} {:#x}: target {:#x} {:?} {}x{} sw_mode {} pipe_aligned {} not cleared ({why})", f.index, m.base, t.base, t.format, t.width, t.height, t.sw_mode, m.pipe_aligned as u8));
                self.meta_unresolved(t.base, why);
            }
            return Ok(());
        };
        let lo = m.origin();
        // A target bound to some slices of an array (a shadow map's faces are cleared and drawn one slice at a time) has the
        // metadata of those slices cleared: choose between the bound run and the described prefix. HTILE can belong to a
        // larger held image, so search for a fill first and leave it pending until the overlapping layers are proved.
        let htile = matches!(m.kind, MetaKind::Htile { .. });
        let dcc = matches!(m.kind, MetaKind::Dcc { .. });
        if dcc {
            self.refresh_carried_meta();
            self.stale_carried_meta(lo, lo.checked_add(size).ok_or(metaclear::name::EXTENT_UNPROVEN)?)?;
        }
        let (found, slices) = if dcc || htile {
            find_fill(&self.refills.meta, lo, size, t.layers, t.slice, t.slice_count)
        } else {
            fill_pick(&mut self.refills.meta, lo, size, t.layers, t.slice, t.slice_count)
        };
        let f = match found {
            metaclear::Found::Whole(f) => f,
            metaclear::Found::Partial(f) => {
                // ALIAS-07b: part of each layer's HTILE words filled by a known word: the tiles it names (`alias/htile_part.rs`); any other state
                // keeps the refusal below, counted by the reason.
                if htile && self.htile_partial(io, t, m, slices, lo, size).is_ok() {
                    return Ok(());
                }
                self.fill_line(format!("meta fill #{} {what} {lo:#x}+{size:#x}: target {:#x} {:?} not cleared ({})", f.index, t.base, t.format, metaclear::name::FILL_PARTIAL));
                self.meta_unresolved(t.base, metaclear::name::FILL_PARTIAL);
                return Ok(());
            }
            metaclear::Found::None => return Ok(()),
        };
        let head = format!("meta fill #{} {what} {lo:#x}+{size:#x} word {:#010x}: target {:#x} {:?}", f.index, f.word, t.base, t.format);
        let Some(e) = self.active.surfaces.get(&t.base) else { return Ok(()) };
        match m.kind {
            MetaKind::Dcc { comp_swap, shared, .. } => {
                if e.layers != t.layers || !e.aspect.contains(vk::ImageAspectFlags::COLOR) {
                    self.fill_line(format!("{head} not cleared ({})", metaclear::name::EXTENT_UNPROVEN));
                    self.meta_unresolved(t.base, metaclear::name::EXTENT_UNPROVEN);
                    return Ok(());
                }
                // A whole comp to single fill (every key 0x10): no clear colour in the metadata, the colour of every block is the first texel of its 256 byte block.
                // Where those texels are the game's own CPU-side data (the data bytes are a held one-byte fill the game's dispatch made, `single_fill_value`) every block
                // has the colour the fill's byte makes, so the image is that colour: the clear below, the cheapest way and the native clear. Else the PC way is the copies-only
                // compose over the image's own texels (`target_comp_to_single`), not a refusal.
                let single = !shared && metaclear::dcc_code(f.word) == Err(metaclear::name::DCC_COMP_TO_SINGLE);
                let known = if single { self.single_fill_value(e) } else { None };
                if single && known.is_none() {
                    return self.target_comp_to_single(io, t, m, f, slices, lo, size, &head);
                }
                let range = layers_range(full_range(e.aspect, e.levels, e.layers), slices);
                let value = if shared {
                    Err(metaclear::name::DCC_SHARED_UNRESOLVED)
                } else if let Some((_, value)) = known {
                    Ok(value)
                } else {
                    metaclear::dcc_code(f.word).and_then(|code| metaclear::dcc_clear(code, t.format, comp_swap, None))
                };
                let value = match value {
                    Ok(v) => v,
                    Err(why) => {
                        let line = format!("{head} not cleared ({why})");
                        self.fill_line(line);
                        // An uncompressed word is no clear but it says the data bytes are plain texels (`images/metastate.rs`, ALIAS-12).
                        if why == metaclear::name::DCC_UNCOMPRESSED && slices.is_none() {
                            self.refills.meta.take(lo, lo + size);
                            self.meta_set_plain(t.base, lo, lo + size);
                        }
                        self.meta_unresolved(t.base, why);
                        return Ok(());
                    }
                };
                let bytes = match slices {
                    None => (lo, lo + size),
                    Some((first, count)) => slice_run(lo, size, t.layers, first, count)
                        .ok_or(metaclear::name::EXTENT_UNPROVEN)?,
                };
                let source = target_fill_placement::<false>(io.arena, GuestRange { base: bytes.0, len: bytes.1 - bytes.0 }, 0, None)?;
                io.rec.buffer_use(source, Use::Read);
                self.record_target_color_clear(io, t.base, e.image, range, value, bytes, f)?;
                let e = self.active.surfaces.get_mut(&t.base).expect("the recorded image is still held");
                if D::WHAT_IF {
                    writer_spans::transfer_clear(io.rec, e, range, Some(bytes));
                }
                self.refills.meta.take(bytes.0, bytes.1);
                // The colour plane is the image's only aspect: the clear covers the whole image, or the bound slices of it.
                if slices.is_none() {
                    e.pending = pending_after_meta_clear(&e.pending, &[name::TARGET_DCC], true);
                }
                let bits = unsafe { value.uint32 };
                let line = format!("{head} cleared to {bits:08x?}{}", slices.map_or(String::new(), |s| format!(" (slices {}..{})", s.0, s.0 + s.1)));
                self.after_meta_clear(t.base, Some(slices.unwrap_or((0, 0))));
                self.fill_line(line);
                if let Some((byte, _)) = known {
                    let cmd = crate::gpu::native_frame::compute::cmd_name(self.contents.ledger.cmd);
                    let text = Self::comp_to_single_clear_line(f.index, f.word, (lo, size), t, &cmd, byte, bits);
                    self.comp_to_single_trace(text);
                }
            }
            // A colour target's CMASK is cleared through its clear job (`plan_color_clear`), never through this depth path; a fill that
            // arrives here is named, not guessed.
            MetaKind::Cmask { .. } => {
                self.fill_line(format!("{head} not cleared ({})", metaclear::name::CMASK_FMASK_FILL_UNMODELED));
                self.meta_unresolved(t.base, metaclear::name::CMASK_FMASK_FILL_UNMODELED);
            }
            MetaKind::Htile { depth_bits, stencil_clear, tile_stencil_disabled } => {
                let c2 = match metaclear::htile_clear(f.word, depth_bits, stencil_clear, tile_stencil_disabled, t.guest_format()) {
                    Ok(c2) => c2,
                    // ALIAS-07b: a word that is not the whole fast-clear word may still be Mesa's clear or uncompressed word for one aspect.
                    Err(metaclear::name::HTILE_WORD) => {
                        self.htile_by_parts(io, t, m, f, slices, &head);
                        return Ok(());
                    }
                    Err(why) => {
                        // An uncompressed word is no clear but it says the data bytes are plain texels (`images/metastate.rs`, ALIAS-12).
                        if slices.is_none() && crate::gpu::native_frame::images::refill::metastate::htile_uncompressed(f.word, !tile_stencil_disabled) {
                            self.meta_set_plain(t.base, lo, lo.saturating_add(size));
                        }
                        let line = format!("{head} not cleared ({why})");
                        self.fill_line(line);
                        self.meta_unresolved(t.base, why);
                        return Ok(());
                    }
                };
                self.htile_record_clear(io, t, m, f, c2, slices, &head);
            }
        }
        Ok(())
    }

    /// A whole comp to single (0x10) fill met the DCC bind of the colour target `t` (`meta_clear`). The PS5 reads every block of the target as the first texel of its
    /// 256 byte block (Mesa radv `radv_clear_dcc_comp_to_single`: the clear value is stored "at the beginning of every 256B block", `dcccompose.rs`), so the target's
    /// texels become, block by block, the colour the block's first texel holds. The PC way is `dcccompose.rs`: Vulkan copies of the image's own texels through one
    /// scratch image, no shader, no CPU read of any texel. It is taken here when
    /// * the blocks are addressed (`dcckeymap::uniform_singles`: every swizzle mode that has DCC, every sample count, every level including the mip tail's, every layer, an
    ///   element size with a block rule; no key is placed, a whole fill needs none),
    /// * the first texels are the engine's own: a native write was recorded for the image (this frame, or an earlier frame's work made it), no writer of it was refused, no other hole is named and the arena owes it no cell
    ///   (else the texels the compose would read are not the game's, and the refusal stays, named, with the reason in the trace line),
    /// * the compose fits the frame's budget (`dcccompose.rs::compose_measure`: the device's report, not a number) and the device offers the copies.
    /// Every outcome is one capped trace line (`dcc comp_to_single`). Over every budget the refusal keeps its name `target_dcc_comp_to_single` and the line names the
    /// measured need. Cost: the tile walk (three table lookups a tile) and the copy regions (`Cost`), once per fill taken; nothing per draw.
    #[allow(clippy::too_many_arguments)]
    fn target_comp_to_single(&mut self, io: &mut Io<'_>, t: &TargetSpec, m: MetaBind, f: metaclear::MetaFill, slices: Option<(u32, u32)>, lo: u64, size: u64, head: &str) -> Result<(), &'static str> {
        use crate::gpu::native_frame::images::refill::{dcccompose, dcckeys};
        let name_why = metaclear::name::DCC_COMP_TO_SINGLE;
        let mut measured = None;
        let planned: Result<Box<dcckeys::Compose>, &'static str> = (|| {
            let e = self.active.surfaces.get(&t.base).ok_or("image_missing")?;
            let shape = dcckeys::target_shape(t, e, m.pipe_aligned).ok_or("layout_unproven")?;
            let mut c = dcckeys::uniform_single_compose(&shape, size).map_err(|(refusal, _)| refusal)?;
            // The bound slices only: a target bound to some slices of an array has the keys of those slices composed (`slice_run`, as the clear arm).
            if let Some((first, count)) = slices {
                let keep: Vec<bool> = c.singles.iter().map(|r| r.layer >= first && r.layer < first.saturating_add(count)).collect();
                let mut at = 0;
                c.singles.retain(|_| { at += 1; keep[at - 1] });
                let mut at = 0;
                c.origins.retain(|_| { at += 1; keep[at - 1] });
                if c.singles.is_empty() {
                    return Err("slices_outside_image");
                }
            }
            measured = Some(self.compose_measure(e.format, &c));
            // The texels the compose reads are the engine's own recorded ones.
            let (first_layer, layer_count) = slices.unwrap_or((0, e.layers));
            let ledger = &self.contents.ledger;
            let base = t.base;
            // Every level the compose writes, the mip tail's levels included.
            let cells: Vec<(u64, u32, u32)> = (0..e.levels.max(1))
                .flat_map(|level| (first_layer..first_layer.saturating_add(layer_count)).map(move |layer| (base, level, layer))).collect();
            if !(ledger.is_recorded(base) || e.native_made) {
                return Err("first_texels_never_written");
            }
            if cells.iter().any(|key| ledger.refused.contains(key)) {
                return Err("first_texels_writer_refused");
            }
            // A write of an earlier frame (`native_made`) is the engine's own contents (an image it carried incomplete is refused below); this frame's writes must have
            // overwritten every texel of every cell the compose writes, else a block's first texel is one nobody wrote.
            if !e.native_made && !cells.iter().all(|key| ledger.recorded.contains(key) && ledger.cover_full(key)) {
                return Err("first_texels_not_fully_written");
            }
            if e.pending.iter().any(|n| n != name::TARGET_DCC) || e.incomplete || e.stale || e.saved_gpu {
                return Err("first_texels_other_hole");
            }
            if self.refill_view_owed(t.base, (0, e.levels.saturating_sub(1)), (first_layer, layer_count)) {
                return Err("first_texels_owed_by_arena");
            }
            Ok(c)
        })();
        let result = planned.and_then(|c| {
            let format = self.active.surfaces.get(&t.base).map(|e| e.format).ok_or("image_missing")?;
            let scratches = self.compose_prepare_for(format, &c).map_err(|(why, cost)| {
                measured = measured.map(|m: dcccompose::Measure| dcccompose::Measure { cost, ..m });
                why
            })?;
            let tiles = c.singles.len();
            self.dcc_compose_record(io, t.base, &c, scratches).map(|()| tiles)
        });
        let word = f.word;
        let cmd = crate::gpu::native_frame::compute::cmd_name(self.contents.ledger.cmd);
        let line = Self::comp_to_single_line(&result, f.index, word, (lo, size), t, &cmd, measured.as_ref());
        self.comp_to_single_trace(line);
        match result {
            Ok(tiles) => {
                let bytes = match slices {
                    None => (lo, lo + size),
                    Some((first, count)) => slice_run(lo, size, t.layers, first, count).ok_or(metaclear::name::EXTENT_UNPROVEN)?,
                };
                self.refills.meta.take(bytes.0, bytes.1);
                let Some(e) = self.active.surfaces.get_mut(&t.base) else { return Ok(()) };
                if D::WHAT_IF {
                    let range = layers_range(full_range(e.aspect, e.levels, e.layers), slices);
                    writer_spans::transfer_clear(io.rec, e, range, None);
                }
                // Every texel of every block of the bound slices was rewritten from the block's first texel: the DCC start hole is gone for a whole image.
                if slices.is_none() {
                    e.pending = pending_after_meta_clear(&e.pending, &[name::TARGET_DCC], true);
                    e.created_holes = !e.pending.is_empty();
                }
                let range = e.range.filter(|_| e.made != Made::Depth);
                if let Some((b, l)) = range {
                    self.fills_subtract(b, b + l);
                }
                // The image now holds what a reader of the PS5 sees (every block's colour): the same state a fast clear leaves (`metastate.rs`, `Cleared`); some slices
                // only: no state, as `after_meta_clear` leaves it.
                if slices.is_none() {
                    self.meta_set_cleared(t.base);
                } else {
                    self.meta_reset_image(t.base);
                }
                self.fill_line(format!("{head} composed from comp to single ({tiles} tiles)"));
                Ok(())
            }
            Err(why) => {
                self.fill_line(format!("{head} not cleared ({name_why}: {why})"));
                self.meta_unresolved(t.base, name_why);
                Ok(())
            }
        }
    }

    /// Records the clear an HTILE fill asks for (`c2`) over the bound layers and takes the fill: the part of `meta_clear` every HTILE word that
    /// names a clear shares.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::gpu::native_frame::images) fn htile_record_clear(&mut self, io: &mut Io<'_>, t: &TargetSpec, m: MetaBind, f: metaclear::MetaFill, c2: metaclear::DepthClear, slices: Option<(u32, u32)>, head: &str) {
        let _ = self.try_record_htile_clear(io, t, m, f, c2, slices, head);
    }

    pub(in crate::gpu::native_frame::images) fn try_record_htile_clear(&mut self, io: &mut Io<'_>, t: &TargetSpec, m: MetaBind, f: metaclear::MetaFill, c2: metaclear::DepthClear, slices: Option<(u32, u32)>, head: &str) -> Result<(), &'static str> {
        let Some(at) = self.initialization_at else {
            return self.try_record_htile_clear_with_receipts(io, t, m, f, c2, slices, head, None);
        };
        let entry = self.active.surfaces.get(&t.base).ok_or(name::IMAGE_CREATE)?;
        let mut surface = Surface {
            image: entry.image, base: t.base, aspect: vk::ImageAspectFlags::DEPTH, image_aspect: entry.aspect,
            format: entry.format, extent: vk::Extent3D { width: entry.width, height: entry.height, depth: entry.depth },
            view: vk::ImageView::null(),
        };
        let key = ViewKey {
            ty: if entry.layers == 1 { vk::ImageViewType::TYPE_2D } else { vk::ImageViewType::TYPE_2D_ARRAY }.as_raw(),
            format: entry.format.as_raw(), aspect: surface.aspect.as_raw(), comps: [0; 4],
            levels: (0, entry.levels), layers: (0, entry.layers), min_lod: 0, slices: (0, 0), purpose: Purpose::Depth,
        };
        surface.view = self.view(t.base, key)?;
        let depth = self.register_bound_surface(surface)?;
        let stencil = if c2.stencil.is_some() {
            surface.aspect = vk::ImageAspectFlags::STENCIL;
            surface.view = self.view(t.base, ViewKey { aspect: surface.aspect.as_raw(), ..key })?;
            Some(self.register_bound_surface(surface)?)
        } else { None };
        let ordinal = io.rec.begin_texture_lifetime(at)?;
        let mut writes = Vec::new();
        let result = io.rec.write_claims().and_then(|claims| claims.operation(at, ordinal))
            .and_then(|op| self.try_record_htile_clear_with_receipts(io, t, m, f, c2, slices, head,
                Some((op, depth, stencil, &mut writes))));
        let ended = io.rec.finish_texture_lifetime(false);
        if !writes.is_empty() {
            self.initialization_writes.push(writes);
        }
        result.and(ended)
    }

    /// Receipt-producing variant for a genuine immediate HTILE clear. The
    /// target view is registered before calling. The caller publishes the
    /// receipts after releasing the image lock.
    pub(in crate::gpu::native_frame::images) fn try_record_htile_clear_with_receipts(
        &mut self, io: &mut Io<'_>, t: &TargetSpec, m: MetaBind, f: metaclear::MetaFill,
        c2: metaclear::DepthClear, slices: Option<(u32, u32)>, head: &str,
        output: Option<(Operation, Surface, Option<Surface>, &mut Vec<RecordedWrite>)>,
    ) -> Result<(), &'static str> {
        let e = self.active.surfaces.get(&t.base).ok_or(name::IMAGE_CREATE)?;
        let clear_layers = slices.unwrap_or((0, t.layers));
        if let Err(why) = e.check_htile_clear(m, t, clear_layers, c2) {
            self.meta_unresolved(t.base, why);
            return Err(why);
        }
        let slices = (clear_layers != (0, e.layers)).then_some(clear_layers);
        // The layout without stencil results covers the depth plane only: the stencil plane is not touched.
        let aspect = if c2.stencil.is_some() { vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL } else { vk::ImageAspectFlags::DEPTH };
        let value = vk::ClearDepthStencilValue { depth: c2.depth, stencil: c2.stencil.unwrap_or(0) };
        let range = layers_range(full_range(aspect, e.levels, e.layers), slices);
        // A live compute queue may record this graphics-only clear in a side batch (`record_depth_clear`).
        if !io.rec.graphics_work_offered() {
            let why = name::IMAGE_DEPTH_CLEAR_QUEUE;
            io.holes.hole(Hole::new(why, t.base));
            self.fill_line(format!("{head} not cleared ({why})"));
            self.meta_unresolved(t.base, why);
            return Err(why);
        }
        if let Some((op, surface, stencil, out)) = output {
            if surface.image != e.image || surface.base != t.base || surface.format != e.format
                || !surface.image_aspect.contains(aspect) || !io.rec.graphics_queue()
            {
                return Err(name::IMAGE_DEPTH_CLEAR_QUEUE);
            }
            let mut jobs = Vec::new();
            for (plane, bits) in [(DsPlane::Depth, Some(c2.depth.to_bits())), (DsPlane::Stencil, c2.stencil)] {
                let Some(bits) = bits else { continue };
                let aspect = match plane { DsPlane::Depth => vk::ImageAspectFlags::DEPTH, DsPlane::Stencil => vk::ImageAspectFlags::STENCIL };
                let surface = if plane == DsPlane::Stencil { stencil.ok_or("resource_image_layout_unavailable")? }
                    else { surface };
                let versions = self.image_content_history();
                let id = versions.identity(surface)?;
                let layout = versions.layout(id, aspect)?;
                let content = depth_restore::plane_clear_content(plane, bits)?;
                for level in 0..e.levels {
                    for layer in layer_span(clear_layers) {
                        let resource = history::Resource::Image { id, surface, span: Span { base: t.base, lo: level, hi: level, first: layer, count: 1 } };
                        let reach = Region { resource, bytes: Self::resource_cell_bytes(layout, level, layer)?, rect: None, z: None, samples: None };
                        let backing = self.resource_backing(io.arena, reach)?;
                        let stores = backing.iter().map(|&run| Store {
                            region: Region { bytes: backing_bytes(run), ..reach },
                            overwrite: Coverage::Whole, content, origin: None,
                        }).collect();
                        jobs.push(ImageInitialization { reach, backing, stores });
                    }
                }
            }
            record_image_initializations(io, op, &jobs, out, |io, _| {
                if Self::record_depth_clear_in(io, e, range, value) { Ok(()) }
                else { Err(io.rec.failed().unwrap_or(name::IMAGE_DEPTH_CLEAR_QUEUE)) }
            })?;
        } else if !Self::record_depth_clear(io, e, range, value) {
            return Err(io.rec.failed().unwrap_or(name::IMAGE_DEPTH_CLEAR_QUEUE));
        }
        if D::WHAT_IF {
            writer_spans::transfer_clear(io.rec, e, range, Some((f.lo, f.hi)));
        }
        let (lo, hi) = m.void_range();
        self.refills.meta.take(lo, hi);
        self.after_htile_clear(t.base, c2, slices, f, head);
        Ok(())
    }

    pub(in crate::gpu::native_frame::images) fn after_htile_clear(&mut self, base: u64, clear: metaclear::DepthClear, slices: Option<(u32, u32)>, fill: metaclear::MetaFill, head: &str) {
        let Some(e) = self.active.surfaces.get_mut(&base) else { return };
        // The plane-free ledger can mark a layer whole only when both aspects have proven contents.
        let stencil_proven = clear.stencil.is_some() || (e.stencil.is_some() && !e.stencil_tiled && e.stencil_absorbed);
        let whole = stencil_proven || !e.aspect.contains(vk::ImageAspectFlags::STENCIL);
        let dropped: &[&str] = if stencil_proven { &[name::TARGET_HTILE, "target_depth", name::TARGET_STENCIL] } else { &[name::TARGET_HTILE, "target_depth"] };
        let clear_layers = slices.unwrap_or((0, e.layers));
        let mut aspects = vk::ImageAspectFlags::DEPTH;
        if clear.stencil.is_some() {
            aspects |= vk::ImageAspectFlags::STENCIL;
            e.stencil_fill = None;
            e.stencil_absorbed = false;
            e.stencil_served = None;
            if slices.is_none() {
                e.stencil_hole = false;
            }
        }
        if let Some(contents) = &mut e.depth_contents {
            contents.clear(clear_layers, aspects);
        }
        if slices.is_none() {
            e.pending = pending_after_meta_clear(&e.pending, dropped, whole);
        }
        self.stand.epoch += 1;
        self.alias_depth_dependencies_with(base, clear_layers, aspects, clear.stencil.is_some());
        self.alias_write_extent(base, Some((0, 0, clear_layers)));
        self.fills_subtract_written(base, Some((0, 0, clear_layers)));
        self.refill_cleared(base, 0, 0, clear_layers);
        let line = format!("{head} cleared to depth {} stencil {:?}{}", clear.depth, clear.stencil, slices.map_or(String::new(), |s| format!(" (slices {}..{})", s.0, s.0 + s.1)));
        self.after_meta_clear(base, if whole { slices.or(Some((0, 0))) } else { None });
        self.remember_htile_clear(base, clear_layers, clear, fill);
        self.fill_line(line);
    }

    /// The stencil aspect of the depth image at `base` cleared to `byte`: a whole-plane one-byte fill of its stencil plane
    /// (the plane is one byte a texel, so every sample's stencil is `byte`). Vulkan vkCmdClearDepthStencilImage says pRanges
    /// names the "aspects to be cleared". The clear names VK_IMAGE_ASPECT_STENCIL_BIT alone. Cost: one clear per fill and image.
    pub(in crate::gpu::native_frame::images) fn clear_stencil_plane(&mut self, io: &mut Io<'_>, base: u64, byte: u8) {
        let Some(e) = self.active.surfaces.get_mut(&base) else { return };
        if !e.aspect.contains(vk::ImageAspectFlags::STENCIL) {
            return;
        }
        if !e.stencil_clear_proved() {
            return;
        }
        // VUID-vkCmdClearDepthStencilImage-commandBuffer-cmdpool: the command pool
        // "must support VK_QUEUE_GRAPHICS_BIT operations" at every sample count. A live compute queue on a device that offers graphics side batches
        // records the clear in one (`record_depth_clear`, `submit::side`); the refusal stays where the device offers none.
        if !io.rec.graphics_work_offered() {
            e.stencil_absorbed = false;
            e.stencil_served = None;
            e.stencil_hole = true;
            e.created_holes = true;
            e.depth_contents.get_or_insert_with(Default::default).stencil.add(0, u64::from(e.layers));
            if !e.pending.iter().any(|why| why == name::TARGET_STENCIL) {
                e.pending.push(name::TARGET_STENCIL.to_string());
            }
            let why = if e.samples > 1 { name::IMAGE_MSAA_STENCIL_CLEAR_QUEUE } else { name::IMAGE_STENCIL_CLEAR_QUEUE };
            io.holes.hole(Hole::new(why, base));
            return;
        }
        let (value, aspect) = stencil_plane_clear(byte);
        let range = full_range(aspect, e.levels, e.layers);
        if !Self::record_depth_clear(io, e, range, value) {
            return;
        }
        if D::WHAT_IF {
            let source = e.stencil.and_then(|(base, len)| Some((base, base.checked_add(len)?)));
            writer_spans::transfer_clear(io.rec, e, range, source);
        }
        e.note_stencil_fill(byte);
        let layers = e.layers;
        for y in 0..layers {
            self.stencil_mark_equal(base, y, true);
        }
        self.fill_line(format!("fill byte {byte:#04x}: depth image {base:#x} stencil plane made by a stencil-aspect clear"));
    }

    /// Record the clear before consuming its fill or publishing whole-image coverage.
    pub(in crate::gpu::native_frame::images) fn clear_texture_dcc(&mut self, io: &mut Io<'_>, base: u64, clear: TextureDccClear, spec: &TextureSpec) -> Result<(), &'static str> {
        let e = self.active.surfaces.get(&base).expect("texture DCC clear needs a matching image");
        let range = full_range(e.aspect, e.levels, e.layers);
        // Inside an initialization scope the clear is recorded with a history receipt when the game's own fill of the clear words has
        // one, a history version over the metadata bytes and a ready order edge. Where it has none of them (`dcc_clear_unrecorded`: only
        // those three names, raised before anything was recorded), the clear is the plain one of the game's clear value, as it was
        // before receipts existed: no receipt is made and no value is invented.
        let mut recorded = false;
        if let Some(at) = self.initialization_at {
            let ordinal = io.rec.begin_texture_lifetime(at)?;
            let mut writes = Vec::new();
            let result = io.rec.write_claims().and_then(|claims| claims.operation(at, ordinal))
                .and_then(|op| self.record_texture_dcc_initialization(io, op, base, range, clear, &mut writes));
            let ended = io.rec.finish_texture_lifetime(false);
            if result.as_ref().is_err_and(|why| dcc_clear_unrecorded(why)) {
                ended?;
            } else {
                result.and(ended)?;
                self.initialization_writes.push(writes);
                recorded = true;
            }
        }
        if !recorded {
            let e = self.active.surfaces.get(&base).expect("texture DCC clear needs a matching image");
            io.rec.image_use(e.image, e.aspect, Use::TransferDst);
            let cmd = io.rec.cmd();
            if let Some(why) = io.rec.failed().or_else(|| (cmd == vk::CommandBuffer::null()).then_some(name::IMAGE_UPLOAD)) {
                return Err(why);
            }
            unsafe { self.device().device.cmd_clear_color_image(cmd, e.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &clear.value, &[range]) };
        }
        if D::WHAT_IF {
            let e = &self.active.surfaces[&base];
            writer_spans::transfer_clear(io.rec, e, range, Some((clear.fill.lo, clear.fill.hi)));
        }
        let e = self.active.surfaces.get_mut(&base).expect("the recorded image is still held");
        e.pending = pending_after_meta_clear(&e.pending, &[name::TEXTURE_DCC, name::TARGET_DCC], true);
        self.consume_texture_dcc_clear(spec, clear);
        self.after_meta_clear(base, Some((0, 0)));
        Ok(())
    }

    fn record_texture_dcc_initialization(
        &mut self, io: &mut Io<'_>, op: Operation, base: u64, range: vk::ImageSubresourceRange,
        clear: TextureDccClear, out: &mut Vec<RecordedWrite>,
    ) -> Result<(), &'static str> {
        use history::{Access, ClearValue, Content, Dependency, Evidence, Producer, Resource};
        let bytes = GuestRange { base: clear.fill.lo, len: clear.fill.hi - clear.fill.lo };
        let fill = self.lifetime_metadata_fill(bytes)?.ok_or("resource_clear_producer_missing")?;
        if fill.word != clear.fill.word {
            return Err("resource_clear_fill_changed");
        }
        let metadata = Region { resource: Resource::Host, bytes, rect: None, z: None, samples: None };
        let backing = self.resource_backing(io.arena, metadata)?;
        let access = Access::Gpu { op, usage: Use::TransferSrc };
        let mut sources = Vec::new();
        let mut producer = None;
        self.image_content_history().inspect(metadata, &backing, access, &mut |piece, evidence| {
            let Evidence::Version(version) = evidence else { return Err("resource_clear_producer_missing") };
            let Producer::Gpu { write, .. } = &version.producer else { return Err("resource_clear_producer_missing") };
            let declaration = *write.declaration();
            let store = write.store();
            let expected = Self::recorded_clear_fill(declaration, fill, Region { bytes: piece.bytes, ..store.region })?;
            if store.content != expected.content || version.content != expected.content || store.origin.is_some()
                || producer.replace(declaration.op).is_some_and(|previous| previous != declaration.op)
            {
                return Err("resource_clear_fill_changed");
            }
            if !sources.contains(&version.id) {
                sources.push(version.id);
            }
            Ok(())
        })?;
        let producer = producer.ok_or("resource_clear_producer_missing")?;
        if io.arena.queue_order()?.dependency(producer, access).map_err(|stop| stop.0)? != Dependency::Ready {
            return Err("resource_clear_dependency_pending");
        }
        for source in sources {
            self.resource_history().retain(source, op.batch)?;
        }

        let e = &self.active.surfaces[&base];
        let surface = Surface {
            image: e.image, view: vk::ImageView::null(), base, format: e.format, aspect: e.aspect, image_aspect: e.aspect,
            extent: vk::Extent3D { width: e.width, height: e.height, depth: e.depth },
        };
        let key = ViewKey {
            ty: if e.layers == 1 { vk::ImageViewType::TYPE_2D } else { vk::ImageViewType::TYPE_2D_ARRAY }.as_raw(),
            format: e.format.as_raw(), aspect: e.aspect.as_raw(), comps: [0; 4],
            levels: (0, e.levels), layers: (0, e.layers), min_lod: 0, slices: (0, 0), purpose: Purpose::Sampled,
        };
        let view = self.view(base, key)?;
        let surface = self.register_bound_surface(Surface { view, ..surface })?;
        let id = self.image_content_history().identity(surface)?;
        let layout = self.image_content_history().layout(id, surface.aspect)?;
        let content = Content::Clear(ClearValue::Color { format: surface.format, words: unsafe { clear.value.uint32 } });
        let mut jobs = Vec::new();
        for level in 0..range.level_count {
            // A packed tail has shared guest bytes. Its native clear is
            // still issued, while receipts here describe only distinct cells.
            if layout.layout.mips[level as usize].tail.is_some() { continue }
            for layer in 0..range.layer_count {
                let reach = crate::gpu::native_frame::ranges::image_cell(id, layout, surface, level, layer)?;
                let backing = self.resource_backing(io.arena, reach)?;
                let stores = backing.iter().map(|&run| Store {
                    region: Region { bytes: backing_bytes(run), ..reach },
                    overwrite: Coverage::Whole, content, origin: None,
                }).collect();
                jobs.push(ImageInitialization { reach, backing, stores });
            }
        }
        record_image_initializations(io, op, &jobs, out, |io, cb| {
            io.rec.image_use(surface.image, surface.aspect, Use::TransferDst);
            if let Some(why) = io.rec.failed() { return Err(why) }
            if io.rec.cmd() != cb { return Err("resource_transfer_recording_changed") }
            io.rec.clear_color_image(cb, surface.image, range, clear.value);
            Ok(())
        })
    }

    /// `record_depth_clear_in` as one scope of graphics-only work (`Recorder::graphics_work`): on a live compute queue the clear (and the
    /// image's use before it) is recorded in a graphics side batch that closes here. False: nothing was recorded (a failure of the queue is
    /// in `failed`). Cost on a graphics queue: two trait calls; on a compute queue, one batch split per clear.
    fn record_depth_clear(io: &mut Io<'_>, e: &Entry, range: vk::ImageSubresourceRange, value: vk::ClearDepthStencilValue) -> bool {
        io.rec.side_scope_begin();
        let recorded = io.rec.graphics_work() && Self::record_depth_clear_in(io, e, range, value);
        let closed = io.rec.side_scope_end();
        recorded && closed.is_ok()
    }

    fn record_depth_clear_in(io: &mut Io<'_>, e: &Entry, range: vk::ImageSubresourceRange, value: vk::ClearDepthStencilValue) -> bool {
        use issue::barrier::{Initialize, Subresources};
        let init = Initialize { range: Subresources::of(range), aspects: range.aspect_mask };
        if e.samples > 1 {
            io.rec.image_initialize(e.image, e.aspect, init);
        } else {
            io.rec.image_use(e.image, e.aspect, Use::TransferDst);
        }
        let cmd = io.rec.cmd();
        if cmd == vk::CommandBuffer::null() || io.rec.failed().is_some() {
            return false;
        }
        // Vulkan, Clear Commands: "the same value is written to all samples for any pixels being cleared."
        io.rec.clear_depth_stencil_image(cmd, e.image, range, value);
        if e.samples > 1 {
            io.rec.depth_image_cleared(e.image, init, range.aspect_mask.contains(vk::ImageAspectFlags::DEPTH).then_some(value.depth));
        }
        true
    }

    /// A metadata clear establishes whole-image provenance only when it proves every aspect. The level ledger has no planes.
    /// `cleared`: None, the clear did not cover every aspect; Some((0, 0)), it wrote every byte of the image; Some((first,
    /// count)), it wrote every byte of those layers (the other layers keep what they held and their names).
    pub(in crate::gpu::native_frame::images) fn after_meta_clear(&mut self, base: u64, cleared: Option<(u32, u32)>) {
        let Some(e) = self.active.surfaces.get_mut(&base) else { return };
        let range = e.range.filter(|_| e.made != Made::Depth);
        // The bytes a buffer, CP, DMA or fill write owed the cleared layers are no debt: a reader sees the clear (`images/metastate.rs`, ALIAS-12).
        let (levels, layers) = (e.levels, e.layers);
        match cleared {
            Some((0, 0)) => {
                e.filled = (0, e.levels.saturating_sub(1));
                // The clear wrote every byte of the image: what another shape's writer left under it is gone.
                e.pending.retain(|n| n != hole::IMAGE_CONTENTS_UNPROVEN);
                e.deferred.clear();
                e.alias_holes.clear();
                e.created_holes = !e.pending.is_empty();
                e.incomplete = false;
                self.contents.ledger.record_levels(base, 0, e.levels.saturating_sub(1), (0, e.layers));
            }
            Some(layers) => {
                e.created_holes = !e.pending.is_empty();
                e.alias_holes.retain_layers(layer_span(layers));
                self.contents.ledger.record_levels(base, 0, e.levels.saturating_sub(1), layers);
            }
            None => {}
        }
        if let Some((b, l)) = range {
            self.fills_subtract(b, b + l);
        }
        match cleared {
            Some((0, 0)) => {
                self.refill_cleared(base, 0, levels.saturating_sub(1), (0, layers));
                self.meta_set_cleared(base);
            }
            Some(part) => {
                self.refill_cleared(base, 0, levels.saturating_sub(1), part);
                self.meta_reset_image(base);
            }
            None => {}
        }
    }

    /// Whether a proven fill of this frame touches the metadata a DCC texture's T# names (its extent `texture_dcc_meta`, else the
    /// first byte the T# names): the fill ran after the frame start, so the old core's saved image of the texture is no longer what
    /// the memory holds. Cost: a binary search when a fill is held, nothing otherwise.
    pub(in crate::gpu::native_frame::images) fn dcc_meta_touched(&self, s: &TextureSpec) -> bool {
        if !s.dcc || self.refills.meta.is_empty() {
            return false;
        }
        let first = ((u64::from(s.t.raw[6] >> 24)) | (u64::from(s.t.raw[7]) << 8)) << 8;
        if first == 0 {
            return false;
        }
        let hi = texture_dcc_meta(s).map_or(first + 1, |(lo, size)| lo + size);
        !matches!(self.refills.meta.find(first, hi), metaclear::Found::None)
    }

    /// A texture whose T# has `Compression Enable` and whose metadata a proven fill of the frame cleared whole: the value the
    /// image holds. The fill is the dispatch the dataflow proved (`fillproof.rs`) writing one word over the T#'s own metadata
    /// range (`texture_dcc_meta`). A wider fill needs an independently placed held image (`held_dcc_clear`).
    /// The word is a DCC clear code (`metaclear::dcc_code`). Codes 0x00, 0x40,
    /// 0x80 and 0xC0 are taken, in the T#'s own format and number kind for every colour format the T# table names
    /// (`metaclear::dcc_clear_view`; the texture is the first user of the image, so no writing target names another format),
    /// the alpha of a mixed code on the T#'s own `Alpha is on MSB` bit (word 6 bit 22: a reversed swap is the named refusal
    /// `texture_dcc_alpha_swap_unproven`); code 0x20 (the colour is in the writing target's clear registers, which a T# cannot
    /// read) stays refused as `texture_dcc_register_clear_unread`. A fill that does not match, or a code with no value in the
    /// T#'s format, stays pending for a target that binds it, and the texture keeps `texture_dcc`, the frame's text naming why;
    /// a fill that covers the metadata in part only is `texture_dcc_fill_partial`, counted once per range and frame for the
    /// census. Even an exact clear stays pending until a recorder supplies the image's new contents.
    pub(in crate::gpu::native_frame::images) fn texture_dcc_clear_candidate(&mut self, s: &TextureSpec) -> Option<TextureDccClear> {
        let t = &s.t;
        let (lo, size) = match texture_dcc_meta(s) {
            Ok(m) => m,
            Err(why) => {
                // Only a T# whose metadata a fill holds has a line (the survey of every other one is the hole itself).
                let first = if s.dcc { ((u64::from(t.raw[6] >> 24)) | (u64::from(t.raw[7]) << 8)) << 8 } else { 0 };
                if first != 0 {
                    if let metaclear::Found::Whole(f) | metaclear::Found::Partial(f) = self.refills.meta.find(first, first + 1) {
                        self.fill_line(format!("meta fill #{} dcc {first:#x}: texture {:#x} {:?} {}x{} lv{} sw_mode {} not cleared ({why})", f.index, t.base, s.format, t.width, t.height, s.levels, t.sw_mode));
                    }
                }
                return None;
            }
        };
        let hi = lo.checked_add(size)?;
        self.refresh_carried_meta();
        self.stale_carried_meta(lo, hi).ok()?;
        let f = match self.refills.meta.find(lo, hi) {
            metaclear::Found::None => return None,
            metaclear::Found::Whole(f) if f.lo == lo && f.hi == hi => f,
            // Pending::find already proved the same word over every byte. Clip the
            // receipt, not Pending. A failed recording must leave every plane intact.
            metaclear::Found::Whole(f) if self.held_dcc_clear(s).is_ok() => metaclear::MetaFill { lo, hi, ..f },
            metaclear::Found::Partial(f) => {
                // A fill that covers the range in part only: refused by its own name, pending for a target that binds the image, counted.
                if self.census_on() {
                    self.frame_census.dcc_partial.insert(lo);
                }
                self.fill_line(format!("meta fill #{} dcc {:#x}..{:#x} in part of {lo:#x}+{size:#x}: texture {:#x} {:?} not cleared ({})", f.index, f.lo, f.hi, t.base, s.format, name::TEXTURE_DCC_FILL_PARTIAL));
                return None;
            }
            metaclear::Found::Whole(f) => {
                self.fill_line(format!("meta fill #{} dcc {lo:#x}+{size:#x}: texture {:#x} {:?} not cleared ({})", f.index, t.base, s.format, name::TEXTURE_DCC_CLEAR));
                return None;
            }
        };
        let decoded = match metaclear::dcc_code(f.word) {
            // A comp to single fill whose data bytes the game's own dispatch filled with one byte: every block's first texel is that byte, the image is its clear value
            // (`texture_single_fill_value`). Any other data keeps the named refusal (the held-image refresh composes it, `dcckeys.rs::pending_single`).
            Err(metaclear::name::DCC_COMP_TO_SINGLE) => match self.texture_single_fill_value(s) {
                Ok((_, value)) => Ok(TextureDccClear { value, fill: f, code: None }),
                Err(_) => Err(metaclear::name::DCC_COMP_TO_SINGLE),
            },
            other => other.and_then(|code| dcc_code_value(s, code).map(|value| TextureDccClear { value, fill: f, code: Some(code) })),
        };
        match decoded {
            Ok(clear) => Some(clear),
            Err(why) => {
                self.fill_line(format!("{} not cleared ({why})", texture_dcc_fill_line(s, f)));
                None
            }
        }
    }

    /// The bind recorded the clear, so a later bind must not use its initial fill again.
    pub(in crate::gpu::native_frame::images) fn consume_texture_dcc_clear(&mut self, s: &TextureSpec, clear: TextureDccClear) {
        let TextureDccClear { fill, code, .. } = clear;
        self.refills.meta.take(fill.lo, fill.hi);
        let head = texture_dcc_fill_line(s, fill);
        let Some(code) = code else {
            self.fill_line(format!("{head} cleared to the value of its held data fill (comp to single: every block's first texel is the fill's byte)"));
            return;
        };
        if code == metaclear::DccCode::C0000 {
            self.fill_line(format!("{head} cleared to zero"));
        } else {
            // A mixed code whose swap bit is clear took its alpha from stored channel 0.
            let reversed = s.t.raw[6] & DCC_ALPHA_ON_MSB == 0 && !matches!(code, metaclear::DccCode::C1111);
            if self.census_on() {
                self.frame_census.dcc_view_clears += 1;
                self.frame_census.dcc_reversed_clears += u64::from(reversed);
            }
            let how = if reversed { format!("{}; {}: alpha on channel 0 of a reversed swap", name::TEXTURE_DCC_CLEAR_VIEW_FORMAT, name::TEXTURE_DCC_CLEAR_REVERSED_SWAP) } else { name::TEXTURE_DCC_CLEAR_VIEW_FORMAT.to_string() };
            self.fill_line(format!("{head} cleared to code {:#04x} in the T# format ({how})", fill.word & 0xFF));
        }
    }

    #[cfg(test)]
    pub(in crate::gpu::native_frame::images) fn texture_dcc_clear(&mut self, s: &TextureSpec) -> Option<vk::ClearColorValue> {
        let clear = self.texture_dcc_clear_candidate(s)?;
        self.consume_texture_dcc_clear(s, clear);
        Some(clear.value)
    }
}

fn texture_dcc_fill_line(s: &TextureSpec, fill: metaclear::MetaFill) -> String {
    format!("meta fill #{} dcc {:#x}+{:#x} word {:#010x}: texture {:#x} {:?}",
        fill.index, fill.lo, fill.hi - fill.lo, fill.word, s.t.base, s.format)
}

/// The clear value a DCC code means for the texture `s`, in the T#'s own format and number kind (`metaclear::dcc_clear_view`; the alpha of a mixed code on
/// the T#'s own `Alpha is on MSB` bit), in the image's channel order. The one rule of a code's value: a proven fill (`texture_dcc_clear_candidate`) and the keys
/// the game's memory holds (`dcckeys.rs`) both take it here.
pub(in crate::gpu::native_frame::images) fn dcc_code_value(s: &TextureSpec, code: metaclear::DccCode) -> Result<vk::ClearColorValue, &'static str> {
    metaclear::dcc_clear_view(code, s.t.format, s.t.raw[6] & DCC_ALPHA_ON_MSB != 0).map(|value| dcc_value_in_image_order(s, value))
}

/// What one DCC metadata word (every key one byte) makes of a texture's first contents.
#[derive(Clone, Copy)]
pub(in crate::gpu::native_frame::images) enum DccWordStart {
    /// Every key 0xFF (`DCC_UNCOMPRESSED`): the data bytes are the texels, no clear.
    Plain,
    /// Every key one clear code: the image is this value, in the image's channel order.
    Clear(vk::ClearColorValue),
}

/// The decision a metadata word gets, the same for the word of a game fill and for the game's own CPU-side bytes (`dcckeys.rs::cpu_meta_start`): 0xFF is plain
/// (`metaclear::dcc_code`: `DCC_UNCOMPRESSED`), a clear code is its value in the T#'s format (`dcc_code_value`), code 0x20 (the colour is in the writing target's
/// `CB_COLORn_CLEAR_WORD0/1`) is the value of the clear words the game set, `register` (`NativeImages::register_value`), and every other word is the refusal
/// `metaclear::dcc_code` names (`dcc_comp_to_single` for 0x10, `dcc_code_unknown` for a byte that is no code). Pure.
pub(in crate::gpu::native_frame::images) fn dcc_word_start(s: &TextureSpec, word: u32, register: &Result<vk::ClearColorValue, &'static str>) -> Result<DccWordStart, &'static str> {
    match metaclear::dcc_code(word) {
        Err(why) if why == metaclear::name::DCC_UNCOMPRESSED => Ok(DccWordStart::Plain),
        Err(why) => Err(why),
        Ok(metaclear::DccCode::Register) => (*register).map(DccWordStart::Clear),
        Ok(code) => dcc_code_value(s, code).map(DccWordStart::Clear),
    }
}

/// The value is in the T#'s stored channel order; the image's Vulkan format may hold the channels in another (`vkformat`).
fn dcc_value_in_image_order(s: &TextureSpec, value: vk::ClearColorValue) -> vk::ClearColorValue {
    if s.chan == vkformat::IDENTITY_CHAN { value } else { metaclear::clear_in_components(value, s.chan) }
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// Whether the DCC texture the T# describes has metadata a whole proven fill says is uncompressed (covdesc2t3 R24): the fill word is `DCC_UNCOMPRESSED`, 0xFF in every byte
    /// (Mesa `si_pipe.h` `DCC_UNCOMPRESSED`, `metaclear::dcc_code`; PAL `Gfx9DccClearColor` 0xFF, "invalid", the value of a DCC that is not compressed), so every metadata block
    /// says its data is plain: the surface's data bytes are the texels in the T#'s own layout (DCC is lossless and keeps the data surface where it is, Mesa
    /// `ac_set_mutable_tex_desc_fields`: `va + surf_offset`, the metadata at `meta_offset` beside it), and the texture is made as a plain one from them. The fill may cover more than the
    /// texture's extent (every block it covers says uncompressed). A fill of any other word, a partial fill and a metadata nobody filled leave the hole (`texture_dcc`). The fill stays
    /// pending: a target that binds the metadata later sees it as before. The engine's own record of its proven fills (`Pending`, voided by every write over the metadata
    /// and by a shader write through a DCC T#), nothing is read from the GPU. Cost: once per DCC texture made, one lookup.
    pub(in crate::gpu::native_frame::images) fn texture_dcc_plain(&mut self, s: &TextureSpec) -> bool {
        let Ok((lo, size)) = texture_dcc_meta(s) else { return false };
        let Some(hi) = lo.checked_add(size) else { return false };
        self.refresh_carried_meta();
        if self.stale_carried_meta(lo, hi).is_err() {
            return false;
        }
        match self.refills.meta.find(lo, hi) {
            metaclear::Found::Whole(f) if metaclear::dcc_code(f.word) == Err(metaclear::name::DCC_UNCOMPRESSED) => {
                self.fill_line(format!("meta fill #{} dcc {lo:#x}+{size:#x} word {:#010x}: texture {:#x} {:?} plain (uncompressed metadata)", f.index, f.word, s.t.base, s.format));
                true
            }
            _ => false,
        }
    }
}

impl Entry {
    pub(in crate::gpu::native_frame::images) fn check_htile_clear(&self, meta: MetaBind, target: &TargetSpec, layers: (u32, u32), value: metaclear::DepthClear) -> Result<(), &'static str> {
        let proof = self.depth_layout.ok_or(metaclear::name::EXTENT_UNPROVEN)?;
        let prefix = GuestRange { base: meta.base, len: meta.size? };
        // AddrLib's slice stride belongs to the held layout. The shorter bind
        // can name its prefix, and Vulkan clears only the selected subresources.
        if self.format != target.format || !proof.matches_target(target, meta.htile_layout())
            || proof.htile_plane().and_then(|p| p.htile_layers((0, target.layers))) != Some(prefix)
            || layers.0.checked_add(layers.1).is_none_or(|end| end > target.layers)
            || proof.htile_plane().and_then(|p| p.htile_layers(layers)).is_none()
        {
            return Err(metaclear::name::EXTENT_UNPROVEN);
        }
        self.checked_plane(DsPlane::Depth, self.image, (0, 1), layers)?;
        if value.stencil.is_some() {
            let stencil = self.checked_plane(DsPlane::Stencil, self.image, (0, 1), layers)?;
            if stencil.is_plain() {
                return Err(name::TARGET_STENCIL_STORAGE_CHANGED);
            }
        }
        Ok(())
    }

    /// Update stencil provenance after recording the plane clear.
    pub(in crate::gpu::native_frame::images) fn note_stencil_fill(&mut self, byte: u8) {
        self.stencil_fill = Some(byte);
        self.stencil_absorbed = true;
        self.stencil_served = None;
        self.stencil_hole = false;
        if let Some(contents) = &mut self.depth_contents {
            contents.clear((0, self.layers), vk::ImageAspectFlags::STENCIL);
        }
        if self.pending.iter().any(|n| n == name::TARGET_STENCIL) {
            self.pending.retain(|n| n != name::TARGET_STENCIL);
            self.created_holes = !self.pending.is_empty();
        }
    }
}

/// The three misses of `record_texture_dcc_initialization` that leave a DCC clear without a history receipt: no recorded fill of the clear
/// words, a fill other than the one the game's clear named, or an order edge from its producer not yet ready. Each is raised before the
/// recording holds anything, so the clear of the game's own value runs plainly instead.
pub(in crate::gpu::native_frame::images) fn dcc_clear_unrecorded(why: &str) -> bool {
    matches!(why, "resource_clear_producer_missing" | "resource_clear_fill_changed" | "resource_clear_dependency_pending")
}
