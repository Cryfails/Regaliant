use crate::gpu::native_frame::images::{Area, CoverRect, Entry, FrameStart, Hole, ImageDiagnostics, NativeImages, Surface, cover, hole, name};
use ash::vk;
use super::ledger::Ledger;
use super::predicate::ImagePredicate;
use crate::gpu::native_frame::issue::allwhy::what_if::{Outcome, wifdraw::{DrawRule, Visit}};
use ash::vk::Handle as _;
use rdna::seal::{Evaluation, EvaluationPolicy, Provenance, RowKey};

const LOAD_SOURCE: &str = "Vulkan VkAttachmentLoadOp and VkRenderingInfo; current native image incarnation and ledger";
const VIEW_CONTENTS: DrawRule = DrawRule::new("draw.attachment.non_attachment_views", hole::IMAGE_CONTENTS_UNPROVEN, "Vulkan VkImageSubresourceRange; NativeImages::unproven_view and image ledger");
const VIEW_ROW: RowKey<'static> = RowKey { family: "wifdraw", owner: "images/attachment.rs::unproven_view",
    check: "draw.attachment.non_attachment_views", part: "route/occurrence",
    prerequisite: "held read-view incarnation, color/depth/stencil aspect, each requested mip and layer" };
const CELL_CONTENTS: DrawRule = DrawRule::new("draw.attachment.cell_contents", hole::IMAGE_CONTENTS_UNPROVEN, LOAD_SOURCE);

fn identity_matches(e: &Entry, surface: &Surface, level: u32) -> bool {
    // The surface of a draw at `level` of a chain has that level's extent (Vulkan "Conventional Images"); level 0 is the image's own.
    e.image == surface.image && e.format == surface.format && super::target_spec::mip_extent(e.width, e.height, level) == (surface.extent.width, surface.extent.height)
}

fn is_color(e: &Entry, surface: &Surface) -> bool {
    e.aspect == vk::ImageAspectFlags::COLOR && surface.aspect == e.aspect && surface.image_aspect == e.aspect
}

fn extent_nonzero((width, height): (u32, u32)) -> bool {
    width != 0 && height != 0
}

fn image_shape(e: &Entry) -> bool {
    !e.volume && e.levels != 0
}

fn area_inside(rect: CoverRect, extent: (u32, u32)) -> bool {
    cover::clip(rect, extent) == Some(rect)
}

fn inside_layers(first: u32, count: u32, layers: u32) -> Option<u32> {
    first.checked_add(count).filter(|&end| count != 0 && end <= layers)
}

#[derive(Clone, Copy)]
pub(in crate::gpu::native_frame::images) enum AttachmentGate<'a> {
    Incarnation(Option<&'a Entry>),
    Identity(&'a Entry, &'a Surface, u32),
    Extent((u32, u32)),
    Shape(&'a Entry),
    Aspect(&'a Entry, &'a Surface),
    Area(CoverRect, (u32, u32)),
}

impl AttachmentGate<'_> {
    pub(in crate::gpu::native_frame::images) fn row(&self) -> RowKey<'static> {
        let check = match self {
            Self::Incarnation(_) => "draw.attachment.incarnation_present",
            Self::Identity(..) => "draw.attachment.surface_identity",
            Self::Extent(_) => "draw.attachment.extent_nonzero",
            Self::Shape(_) => "draw.attachment.image_shape",
            Self::Aspect(..) => "draw.attachment.color_aspect",
            Self::Area(..) => "draw.attachment.area_inside_extent",
        };
        RowKey { family: "wifdraw", owner: "images/attachment.rs::holes", check,
            part: "slot/area/layer", prerequisite: "real Surface and first layer/count/rectangle" }
    }
}

#[inline(always)]
fn attachment_gate_predicate<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, input: AttachmentGate<'_>) -> bool {
    let passed = match input {
        AttachmentGate::Incarnation(entry) => entry.is_some(),
        AttachmentGate::Identity(entry, surface, level) => identity_matches(entry, surface, level),
        AttachmentGate::Extent(extent) => extent_nonzero(extent),
        AttachmentGate::Shape(entry) => image_shape(entry),
        AttachmentGate::Aspect(entry, surface) => is_color(entry, surface),
        AttachmentGate::Area(rect, extent) => area_inside(rect, extent),
    };
    if passed {
        rdna::decide!(P, evaluation, "draw.attachment.load_guard.accept", true)
    } else {
        rdna::decide!(P, evaluation, "draw.attachment.load_guard.refuse", false)
    }
}

#[inline(always)]
pub(in crate::gpu::native_frame::images) fn admit_attachment_gate<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, input: AttachmentGate<'_>) -> bool {
    let accepted = attachment_gate_predicate(evaluation, input);
    rdna::consume_decision!(P, evaluation, "draw.attachment.load_guard.admission", accepted)
}

#[inline(always)]
fn load_attachment_gate<const MARK: bool>(input: AttachmentGate<'_>, surface: &Surface, part: u8,
    value: Option<u64>, shadow: Option<&mut Visit<'_>>,
) -> bool {
    if MARK && let Some(visit) = shadow {
        let row = input.row();
        let scenario = super::target_spec::colorproof::PAIR_SLOTS.get(part as usize).copied().unwrap_or("attachment");
        let accepted = if let Some(mut evaluation) = visit.replay_target_evaluation(row, scenario, "load_operand",
            surface.image.as_raw(), 0, "bound color surface and attachment load region") {
            admit_attachment_gate(&mut evaluation, input)
        } else {
            admit_attachment_gate(&mut Evaluation::off(), input)
        };
        visit.check(DrawRule::new(row.check, hole::IMAGE_CONTENTS_UNPROVEN, LOAD_SOURCE), part, Outcome::Exact(accepted), value);
        return accepted;
    }
    admit_attachment_gate(&mut Evaluation::off(), input)
}

pub(in crate::gpu::native_frame::images) const LAYER_SPAN: RowKey<'static> = RowKey {
    family: "wifdraw", owner: "images/attachment.rs::holes", check: "draw.attachment.layer_span",
    part: "slot/area/layer", prerequisite: "real Surface and first layer/count/rectangle",
};

#[inline(always)]
fn attachment_layers_predicate<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, first: u32, count: u32, layers: u32) -> Option<u32> {
    match inside_layers(first, count, layers) {
        Some(end) => rdna::decide!(P, evaluation, "draw.attachment.layer_span.inside", Some(end)),
        None => rdna::decide!(P, evaluation, "draw.attachment.layer_span.outside", None),
    }
}

#[inline(always)]
pub(in crate::gpu::native_frame::images) fn admit_attachment_layers<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    first: u32, count: u32, layers: u32,
) -> Option<u32> {
    let end = attachment_layers_predicate(evaluation, first, count, layers);
    rdna::consume_decision!(P, evaluation, "draw.attachment.layer_span.admission", end)
}

pub(in crate::gpu::native_frame::images) const REFILL_CURRENT: RowKey<'static> = RowKey { family: "wifdraw", owner: "images/attachment.rs::holes",
    check: "draw.attachment.refill_current", part: "predicate part", prerequisite: "valid colour attachment cell" };

#[inline(always)]
fn attachment_refill_predicate<P: EvaluationPolicy, D: ImageDiagnostics>(evaluation: &mut Evaluation<'_, P>,
    images: &NativeImages<D>, base: u64, level: u32, layer: u32,
) -> bool {
    if images.refill_view_owed(base, (level, level), (layer, 1)) {
        rdna::decide!(P, evaluation, "draw.attachment.refill.owed", false)
    } else {
        rdna::decide!(P, evaluation, "draw.attachment.refill.current", true)
    }
}

#[inline(always)]
pub(in crate::gpu::native_frame::images) fn admit_attachment_refill<P: EvaluationPolicy, D: ImageDiagnostics>(evaluation: &mut Evaluation<'_, P>,
    images: &NativeImages<D>, base: u64, level: u32, layer: u32,
) -> bool {
    let current = attachment_refill_predicate(evaluation, images, base, level, layer);
    rdna::consume_decision!(P, evaluation, "draw.attachment.refill.admission", current)
}

#[inline(always)]
fn cell_contents<const MARK: bool, D: ImageDiagnostics>(
    ledger: &Ledger<D>, cell: (u64, u32, u32), rect: CoverRect, extent: (u32, u32),
    created: bool, incomplete: bool, part: u8, shadow: Option<&mut Visit<'_>>,
) -> Option<&'static str> {
    let reason = ledger.unproven_attachment(cell, rect, extent, created, incomplete);
    if MARK && let Some(visit) = shadow {
        let arm = reason.unwrap_or(hole::IMAGE_CONTENTS_UNPROVEN);
        ImagePredicate::legacy_branch::<MARK>(CELL_CONTENTS.id(), reason.is_none(), "proved", arm, |marker| {
            visit.image_predicate(CELL_CONTENTS, part, Some(u64::from(cell.2)), arm, marker);
        });
    }
    reason
}

fn what_if_completed_store<D: ImageDiagnostics>(
    ledger: &Ledger<D>, cell: (u64, u32, u32), rect: CoverRect, extent: (u32, u32),
    created: bool, incomplete: bool, part: u8, visit: &mut Visit<'_>,
) {
    // Settling the store changes its completion state. Coverage is an
    // independent ledger entry and must be retained, including a partial cover.
    let mut settled = Ledger::<super::NoDiag>::default();
    if ledger.refused.contains(&cell) { settled.refused.insert(cell); }
    if ledger.named.contains(&cell.0) { settled.named.insert(cell.0); }
    if let Some(covered) = ledger.cover.get(&cell) {
        settled.cover.insert(cell, covered.clone());
    }
    let reason = if let Some(mut evaluation) = visit.settled_attachment_evaluation() {
        settled.settled_attachment_contents(&mut evaluation, cell, rect, extent, created, incomplete)
    } else {
        settled.unproven_attachment(cell, rect, extent, created, incomplete)
    };
    visit.report_settled_attachment(CELL_CONTENTS, part, cell.2, reason);
}

#[cfg(test)]
impl NativeImages {
    pub(in crate::gpu::native_frame::images) fn color_attachment_holes(&self, surface: &Surface, layer: u32, rect: CoverRect) -> Vec<Hole> {
        holes(self, surface, (layer, 1), rect)
    }
}

/// VkAttachmentLoadOp: “the previous contents of the image within the
/// render area will be preserved as the initial values.” LOAD preserves the bound image; it cannot
/// recover the result of a newer write through another image at overlapping guest addresses.
/// https://docs.vulkan.org/refpages/latest/refpages/source/VkAttachmentLoadOp.html
pub(in crate::gpu::native_frame::images) fn holes<D: ImageDiagnostics>(images: &NativeImages<D>, surface: &Surface, layers: (u32, u32), rect: CoverRect) -> Vec<Hole> {
    holes_at(images, surface, 0, layers, rect)
}

/// [`holes`] for the attachment at `level` of the image's chain (CB_COLORn_VIEW.MIP_LEVEL): the cells, the refill marks and the
/// surface's extent are that level's.
pub(in crate::gpu::native_frame::images) fn holes_at<D: ImageDiagnostics>(images: &NativeImages<D>, surface: &Surface, level: u32, layers: (u32, u32), rect: CoverRect) -> Vec<Hole> {
    holes_with::<false, D>(images, surface, level, layers, rect, 0, None)
}

fn holes_with<const MARK: bool, D: ImageDiagnostics>(
    images: &NativeImages<D>, surface: &Surface, level: u32, (first, count): (u32, u32), rect: CoverRect,
    part: u8, mut shadow: Option<&mut Visit<'_>>,
) -> Vec<Hole> {
    let unproven = || if MARK { Vec::new() } else { vec![Hole::new(hole::IMAGE_CONTENTS_UNPROVEN, surface.base)] };
    let base = images.canon(surface.base);
    macro_rules! load_gate {
        ($input:expr, $value:expr) => {
            load_attachment_gate::<MARK>($input, surface, part, $value, shadow.as_deref_mut())
        };
    }
    let entry = images.active.surfaces.get(&base);
    let held = load_gate!(AttachmentGate::Incarnation(entry), Some(base));
    let Some(e) = entry.filter(|_| held) else { return unproven() };
    let extent = (surface.extent.width, surface.extent.height);
    let end = if MARK && let Some(visit) = &mut shadow {
        let end = if let Some(mut evaluation) = visit.replay_target_evaluation(LAYER_SPAN, super::target_spec::target_slot(part),
            "load_operand", surface.image.as_raw(), 0, "bound color surface and attachment layer span") {
            admit_attachment_layers(&mut evaluation, first, count, e.layers)
        } else {
            admit_attachment_layers(&mut Evaluation::off(), first, count, e.layers)
        };
        visit.check(DrawRule::new(LAYER_SPAN.check, hole::IMAGE_CONTENTS_UNPROVEN, LOAD_SOURCE), part,
            Outcome::Exact(end.is_some()), Some(base));
        end
    } else {
        admit_attachment_layers(&mut Evaluation::off(), first, count, e.layers)
    };
    let Some(end) = end else { return unproven() };
    // The surface's extent is asked before it is compared with the image: `identity_matches` compares against `mip_extent`, which never yields a zero
    // axis (Vulkan "Conventional Images": `max(floor(extent / 2^level), 1)`, covcb2t2m 579668a13), so a zero extent would be named by the identity gate and
    // the nonzero gate could never be seen to refuse. Both gates refuse by the same hole, so the verdict of a draw is the one it was.
    if !load_gate!(AttachmentGate::Extent(extent), Some(base))
        || !load_gate!(AttachmentGate::Identity(e, surface, level), Some(base))
        || !load_gate!(AttachmentGate::Shape(e), Some(base))
        || !load_gate!(AttachmentGate::Aspect(e, surface), Some(base))
    {
        return unproven();
    }
    if rect.0 >= rect.2 || rect.1 >= rect.3 {
        if MARK && let Some(visit) = &mut shadow {
            let rule = DrawRule::new("draw.attachment.area_inside_extent", hole::IMAGE_CONTENTS_UNPROVEN, LOAD_SOURCE);
            visit.check(rule, part, Outcome::NotApplicable("empty_render_area"), None);
        }
        return Vec::new();
    }
    if !load_gate!(AttachmentGate::Area(rect, extent), None) {
        return unproven();
    }
    let make = |n: &str, layer| Hole {
        name: n.to_owned(), addr: surface.base, at: images.contents.ledger.last_color_store((base, level, layer)).and_then(crate::gpu::native_frame::images::ColorStore::at),
        area: Some(Area { surface: surface.base, x: rect.0, y: rect.1, w: rect.2 - rect.0, h: rect.3 - rect.1 }), detail: Some(layer), span: Some(crate::gpu::native_frame::images::Span { base, lo: level, hi: level, first: layer, count: 1 }),
    };
    let mut holes = Vec::new();
    for layer in first..end {
        // A clean upload interval is initial content evidence. Binding the image or finding its
        // pending list empty is insufficient, including at the first touch of a carried image.
        let created = e.filled.0 != 0 || e.holes().at(level, layer);
        let current = if MARK && let Some(visit) = &mut shadow {
            let pass = if let Some(mut evaluation) = visit.replay_target_evaluation(REFILL_CURRENT, "attachment_load", "refill_cell",
                surface.image.as_raw(), 0, "the attachment cell and the command-local refill ledger") {
                admit_attachment_refill(&mut evaluation, images, base, level, layer)
            } else {
                admit_attachment_refill(&mut Evaluation::off(), images, base, level, layer)
            };
            visit.named(DrawRule::new(REFILL_CURRENT.check, hole::IMAGE_CONTENTS_UNPROVEN, LOAD_SOURCE),
                part, Outcome::Exact(pass), Some(u64::from(layer)), name::IMAGE_MEMORY_WRITE_NOT_APPLIED);
            pass
        } else {
            admit_attachment_refill(&mut Evaluation::off(), images, base, level, layer)
        };
        let owed = !current;
        let reason = if owed {
            if MARK && let Some(visit) = &mut shadow {
                visit.check(CELL_CONTENTS, part, Outcome::Unresolved("attachment_cell_refill_owed"), Some(u64::from(layer)));
            }
            name::IMAGE_MEMORY_WRITE_NOT_APPLIED
        } else {
            let cell = (base, level, layer);
            let ledger = &images.contents.ledger;
            // A sparse cell's cover is the binds the store has applied: while a map change of the image waits, it may name unbound blocks.
            let contents = cell_contents::<MARK, _>(ledger, cell, rect, extent, created, e.incomplete, part, shadow.as_deref_mut())
                .or_else(|| images.sparse_map_pending(e).then_some(hole::IMAGE_CONTENTS_UNPROVEN));
            let Some(reason) = contents else {
                if !MARK && images.retirement.live_retire { trace_prior_store(ledger, cell, rect, "covered", &|| sparse_backing(images, e, cell, rect, extent)); }
                continue;
            };
            if MARK && reason == "color_attachment_store_pending" && let Some(visit) = &mut shadow {
                what_if_completed_store(ledger, cell, rect, extent, created, e.incomplete, part, visit);
            }
            reason
        };
        if MARK { continue; }
        if images.retirement.live_retire {
            let ledger = &images.contents.ledger;
            let cell = (base, level, layer);
            if rect == (0, 0, extent.0, extent.1) && super::alias_probe::first_load_target() == Some(surface.base) {
                super::alias_probe::capture_first_load_cell(ledger, cell, rect, reason);
            }
            trace_prior_store(ledger, cell, rect, reason, &|| sparse_backing(images, e, cell, rect, extent));
        }
        static REPORTS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        if images.retirement.live_retire && crate::gpu::native_frame::draw::attachment_probe(base, &REPORTS) {
            let ledger = &images.contents.ledger;
            let cell = (base, level, layer);
            crate::info!("NFRAME LIVE attachment_probe query cmd={} cell={cell:x?} rect={rect:?} reason={reason} format={:?} sparse={} span={:x?} created={created} incomplete={} pending={:?} dropped={} refused={} cover={:?}",
                crate::gpu::native_frame::compute::cmd_name(ledger.cmd), e.format, e.sparse.is_some(), e.cell_span(level, layer),
                e.incomplete, e.pending, ledger.dropped.contains(&cell), ledger.refused.contains(&cell), ledger.cover.get(&cell));
        }
        let prior = holes.len();
        if reason == hole::READ_BEFORE_WRITE || reason == "color_attachment_store_pending" || owed {
            holes.push(make(reason, layer));
        }
        for n in &e.pending {
            // The alias name is image-wide, while the alias mark and the device-value exception are per cell.
            let applies = match n.as_str() {
                name::CARRY_INCOMPLETE => e.incomplete,
                hole::IMAGE_CONTENTS_UNPROVEN => created,
                _ => created && e.created_holes,
            };
            if applies && (n != reason || reason != hole::READ_BEFORE_WRITE) {
                holes.push(make(n, layer));
            }
        }
        if holes.len() == prior {
            holes.push(make(reason, layer));
        }
    }
    holes
}

/// The backing of the load rectangle of a sparse cell now (`sparse::opening`): None for a dense image, Some(None) when every block under it is bound.
fn sparse_backing<D: ImageDiagnostics>(images: &NativeImages<D>, e: &Entry, (_, level, layer): (u64, u32, u32), rect: CoverRect, extent: (u32, u32)) -> Option<Option<&'static str>> {
    e.sparse.map(|_| images.sparse_opening_unbacked(e, level, layer, rect, extent))
}

/// A query may be a preferred-area probe. Only the display trace names the final refusal.
fn trace_prior_store<D: ImageDiagnostics>(ledger: &Ledger<D>, cell: (u64, u32, u32), rect: CoverRect, reason: &str, sparse: &dyn Fn() -> Option<Option<&'static str>>) {
    use std::sync::{OnceLock, atomic::{AtomicUsize, Ordering::Relaxed}};
    static ENABLED: OnceLock<bool> = OnceLock::new();
    static COVERED: AtomicUsize = AtomicUsize::new(0);
    static MISSING: AtomicUsize = AtomicUsize::new(0);
    if !*ENABLED.get_or_init(|| std::env::var("DS_LIVE_PRESENT_TRACE").as_deref() == Ok("1")) { return; }
    let counter = if reason == "covered" { &COVERED } else { &MISSING };
    if counter.load(Relaxed) >= 96 { return; }
    let prior = ledger.last_color_store(cell);
    let (opening, whole, rgb) = match prior {
        Some(super::ColorStore::Raster { end, .. }) => {
            let read = end.opening_reads.iter().find(|r| (r.surface.base, r.level, r.layers.0) == cell);
            let opening = read.map(|_| end.opening_area);
            let whole = read.is_some_and(|r| end.opening_area == (0, 0, r.surface.extent.width, r.surface.extent.height));
            (opening, whole, end.rgb_image.is_some())
        }
        _ => (None, false, false),
    };
    if reason == "covered" && opening.is_none() { return; }
    if prior.is_none() && !ledger.recorded.contains(&cell) && !ledger.dropped.contains(&cell) { return; }
    if counter.fetch_add(1, Relaxed) >= 96 { return; }
    let writer = prior.and_then(super::ColorStore::at).map(|a| crate::gpu::native_frame::compute::cmd_name(a.cmd()));
    crate::info!("NFRAME LIVE load_probe cell={cell:x?} rect={rect:?} reason={reason} writer={writer:?} opening_whole={whole} rgb_only={rgb} cover={:?} recorded={} dropped={} refused={} opening_rect={opening:?} sparse_backing={:?}",
        ledger.cover.get(&cell), ledger.recorded.contains(&cell), ledger.dropped.contains(&cell), ledger.refused.contains(&cell), sparse());
}

/// A cover belongs to the retained image. The next capture can invalidate it through a changed
/// backing block or a previous-frame writer the image ledger could not account for.
pub(in crate::gpu::native_frame::images) fn keeps_cover(e: &Entry, (base, level, layer): (u64, u32, u32), f: &FrameStart) -> bool {
    admit_carried_cover(&mut Evaluation::off(), e, (base, level, layer), f).is_ok()
}

/// The bytes the carry decision checks (the cell's span, or the image's range where it has none) and the
/// cell's resident subresource, as the attachment's writes publish them (`writer_spans::resident`).
pub(in crate::gpu::native_frame::images) fn carried_cover_read(e: &Entry, (_, level, layer): (u64, u32, u32))
    -> Option<(std::ops::Range<u64>, crate::gpu::native_frame::issue::allwhy::writer_log::ReadVersion)>
{
    use crate::gpu::native_frame::issue::allwhy::writer_log::{Home, ReadVersion};
    let (start, end) = e.cell_span(level, layer)
        .or_else(|| e.range.and_then(|(base, len)| Some((base, base.checked_add(len)?))))?;
    let version = crate::gpu::native_frame::images::writer_spans::resource(e.image, vk::ImageAspectFlags::COLOR, level, layer, Home::Resident);
    (start < end).then_some((start..end, ReadVersion::Ordered(version)))
}

#[inline(always)]
pub(super) fn admit_carried_cover<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    e: &Entry, cell: (u64, u32, u32), f: &FrameStart,
) -> Result<(), &'static str> {
    let cover = carried_cover_predicate(evaluation, e, cell, f);
    rdna::consume_decision!(P, evaluation, "draw.attachment.carried_cover.consume", cover)
}

#[inline(always)]
fn carried_cover_predicate<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    e: &Entry, (base, level, layer): (u64, u32, u32), f: &FrameStart,
) -> Result<(), &'static str> {
    if e.aspect != vk::ImageAspectFlags::COLOR || e.volume || level >= e.levels || layer >= e.layers {
        return rdna::decide!(P, evaluation, "draw.attachment.carried_cover.invalid_cell", Err("carried_cover_cell_outside_color_image"));
    }
    if f.prev.unknown_writer {
        return rdna::decide!(P, evaluation, "draw.attachment.carried_cover.unknown_writer", Err("carried_cover_previous_writer_extent_unknown"));
    }
    if f.prev.surfaces.contains(&base) {
        return rdna::decide!(P, evaluation, "draw.attachment.carried_cover.surface_writer", Err("carried_cover_previous_surface_writer"));
    }
    if f.prev.ranges.len() == 0 && f.changed.is_empty() {
        return rdna::decide!(P, evaluation, "draw.attachment.carried_cover.no_changes", Ok(()));
    }
    let bytes = e.cell_span(level, layer).map(|(start, end)| (start, end - start)).or(e.range);
    let Some((base, len)) = bytes else {
        return rdna::decide!(P, evaluation, "draw.attachment.carried_cover.missing_span", Err("carried_cover_cell_backing_span_missing"));
    };
    if f.prev.ranges.overlaps(base, base.saturating_add(len)) {
        return rdna::decide!(P, evaluation, "draw.attachment.carried_cover.range_writer", Err("carried_cover_previous_range_writer"));
    }
    if crate::gpu::native_frame::images::ledger::meets_block(&f.changed, base, len) {
        return rdna::decide!(P, evaluation, "draw.attachment.carried_cover.changed_block", Err("carried_cover_backing_block_changed"));
    }
    rdna::decide!(P, evaluation, "draw.attachment.carried_cover.disjoint", Ok(()))
}

impl<D: ImageDiagnostics> NativeImages<D> {
    pub(in crate::gpu::native_frame::images) fn visit_read_view(&self, key: u64, lo: u32, hi: u32, layers: (u32, u32), visit: &mut Visit<'_>) {
        let image = self.canon(key);
        let Some(entry) = self.active.surfaces.get(&image) else {
            visit.check(VIEW_CONTENTS, 0, Outcome::Unresolved("read_view_incarnation_not_bound"), Some(key));
            return;
        };
        let Some(end) = inside_layers(layers.0, layers.1, entry.layers).filter(|_| lo <= hi && hi < entry.levels) else {
            visit.check(VIEW_CONTENTS, 0, Outcome::Unresolved("requested_view_outside_held_incarnation"), Some(key));
            return;
        };
        let part = if entry.aspect == vk::ImageAspectFlags::COLOR { 0 } else if image == key { 1 } else { 2 };
        let aspect = ["color", "depth", "stencil"][part as usize];
        visit.guarded("read_uses_held_image_incarnation", |visit| {
            for mip in lo..=hi {
                for layer in layers.0..end {
                    let status = if let Some(mut evaluation) = visit.resource_evaluation(VIEW_ROW, aspect, "requested_cell",
                        Provenance::Premise { missing: "the read reaches this held view",
                            preserved: "held image incarnation, requested aspect and subresource, and ordered image contents" },
                        entry.image.as_raw(), 0, "held_image_view") {
                        self.admit_view_contents(&mut evaluation, entry, image, key, (mip, mip), (layer, 1))
                    } else {
                        self.admit_view_contents(&mut Evaluation::off(), entry, image, key, (mip, mip), (layer, 1))
                    };
                    let cell = (u64::from(mip) << 32) | u64::from(layer);
                    visit.named(VIEW_CONTENTS, part, Outcome::Exact(status.is_none()), Some(cell), status.map_or("-", |(why, _, _)| why));
                }
            }
        });
    }

    pub(in crate::gpu::native_frame::images) fn what_if_color_load(&self, surface: &Surface, level: u32, layers: (u32, u32), rect: CoverRect, part: u8, visit: &mut Visit<'_>) {
        holes_with::<true, D>(self, surface, level, layers, rect, part, Some(visit));
    }

    /// Full subresources share the attachment ledger. A read of a view can reach
    /// every texel, sample and channel in the subresources it names.
    pub(in crate::gpu::native_frame::images) fn unproven_view(&self, image: u64, key: u64, lo: u32, hi: u32, layers: (u32, u32)) -> Option<(&'static str, u32, bool)> {
        let entry = self.active.surfaces.get(&image)?;
        self.admit_view_contents(&mut rdna::seal::Evaluation::off(), entry, image, key, (lo, hi), layers)
    }

    #[inline]
    pub(in crate::gpu::native_frame::images) fn admit_view_contents<P: rdna::seal::EvaluationPolicy>(
        &self, evaluation: &mut rdna::seal::Evaluation<'_, P>, entry: &Entry,
        image: u64, key: u64, levels: (u32, u32), layers: (u32, u32),
    ) -> Option<(&'static str, u32, bool)> {
        let result = self.view_contents_predicate(evaluation, entry, image, key, levels, layers);
        rdna::consume_decision!(P, evaluation, "draw.writer.texture_view.consume", result)
    }

    #[inline]
    fn view_contents_predicate<P: rdna::seal::EvaluationPolicy>(
        &self, evaluation: &mut rdna::seal::Evaluation<'_, P>, entry: &Entry,
        image: u64, key: u64, (lo, hi): (u32, u32), layers: (u32, u32),
    ) -> Option<(&'static str, u32, bool)> {
        if entry.aspect != vk::ImageAspectFlags::COLOR {
            let plane = if image == key { super::DsPlane::Depth } else { super::DsPlane::Stencil };
            if let Some(blocked) = self.contents.ledger.unproven_of_why(image, key, lo, hi, layers, entry.holes_for_plane(plane, layers), entry.incomplete) {
                return rdna::decide!(P, evaluation, "draw.writer.texture_view.plane_unproven", Some(blocked));
            }
            return rdna::decide!(P, evaluation, "draw.writer.texture_view.plane_proven", None);
        }
        let (first, count) = layers;
        let Some(end) = inside_layers(first, count, entry.layers) else {
            return rdna::decide!(P, evaluation, "draw.writer.texture_view.invalid_layers", Some((hole::IMAGE_CONTENTS_UNPROVEN, lo, false)));
        };
        if hi >= entry.levels || hi < lo {
            return rdna::decide!(P, evaluation, "draw.writer.texture_view.invalid_levels", Some((hole::IMAGE_CONTENTS_UNPROVEN, lo, false)));
        }
        for mip in lo..=hi {
            let extent = ((entry.width >> mip).max(1), (entry.height >> mip).max(1));
            let rect = (0, 0, extent.0, extent.1);
            for layer in first..end {
                let cell = (image, mip, layer);
                let created = entry.holes().at(mip, layer);
                if let Some(why) = self.contents.ledger.unproven_attachment(cell, rect, extent, created, entry.incomplete) {
                    let refused = self.contents.ledger.refused.contains(&cell);
                    return rdna::decide!(P, evaluation, "draw.writer.texture_view.color_unproven", Some((why, mip, refused)));
                }
            }
        }
        rdna::decide!(P, evaluation, "draw.writer.texture_view.color_proven", None)
    }
}
