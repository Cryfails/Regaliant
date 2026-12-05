//! Load, store and explicit clear decisions for the depth family.
#![allow(dead_code)] // The prepare path will wire this in when it has checked operation history.

use ash::vk;
use crate::gpu::native_pass::witness::Occurrence;

/// The accepted DRAW and its retained attachment. Ordinals are in executed
/// order across indirect buffers, in the same checked stream as `draw`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct DrawAttachment {
    pub draw: Occurrence,
    pub bind_ordinal: u64,
    pub draw_ordinal: u64,
    pub backing_generation: u64,
    pub image: vk::Image,
    pub view: vk::ImageView,
    pub aspects: vk::ImageAspectFlags,
}

#[derive(Clone, Copy)]
pub(super) struct Samples {
    /// Checked spec+0x40 selector or extracted DB_Z_INFO[3:2] from the constructed record.
    pub constructor_selector: Option<u32>,
    pub view: Option<vk::SampleCountFlags>,
    pub raster: Option<vk::SampleCountFlags>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum ClearStatus {
    Committed,
    Due,
    Unresolved,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum ClearRegion {
    Subresources(vk::ImageSubresourceRange),
    Rect { range: vk::ImageSubresourceRange, rect: vk::Rect2D },
}

#[derive(Clone, Copy, Debug)]
pub(super) struct OrderedClear {
    pub ordinal: u64,
    pub backing_generation: u64,
    pub image: vk::Image,
    pub region: ClearRegion,
    pub depth_bits: Option<u32>,
    pub stencil: Option<u32>,
    /// Set from the checked request and its matching effect receipt or held position.
    pub status: ClearStatus,
}

/// The producer must prove gap-free coverage through this DRAW, including
/// inherited bindings and effects on aliases of the retained allocation.
pub(super) struct CheckedInterval<'a> {
    pub attachment: DrawAttachment,
    pub first_ordinal: u64,
    /// Start of the ordered suffix. Every due position in it must be owned
    /// by the held append and executable in place.
    pub append_from: u64,
    pub samples: Samples,
    /// Defined, current contents over the retained view at LOAD and at DRAW
    /// in the proposed order. A partial clear alone cannot prove this mask.
    pub current: vk::ImageAspectFlags,
    /// Checked absence of outstanding resolves and copies for this interval.
    pub resolve_and_copy_drained: Option<bool>,
    /// Clears for this incarnation in execution order, with the encoded game
    /// payload. An unresolved alias effect precludes this interval proof.
    pub clears: &'a [OrderedClear],
}

#[derive(Debug)]
pub(super) struct Plan<'a> {
    pub load: vk::AttachmentLoadOp,
    pub store: vk::AttachmentStoreOp,
    pub resolve_mode: vk::ResolveModeFlags,
    pub resolve_view: vk::ImageView,
    /// Append at these exact positions under the hold and commit the receipts
    /// with the append. Replanning alone consumes no clear.
    pub due_clears: &'a [OrderedClear],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Refusal {
    SampleCountUnread,
    SampleCountDiffers,
    ReachingAttachmentResolveOperation,
    RenderingBoundaryAndLoadStoreOrder,
}

impl Refusal {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::SampleCountUnread => super::Refusal::SampleCountUnread.name(),
            Self::SampleCountDiffers => super::Refusal::SampleCountDiffers.name(),
            Self::ReachingAttachmentResolveOperation => "reaching_attachment_resolve_operation",
            Self::RenderingBoundaryAndLoadStoreOrder => "rendering_boundary_and_load_store_order",
        }
    }
}

/// Call only under the armed prepare route. All resolutions and copies must
/// already be accounted for; this lane only emits explicit clears.
pub(super) fn decide<'a>(target: DrawAttachment, interval: Option<&CheckedInterval<'a>>) -> Result<Plan<'a>, Refusal> {
    use Refusal::RenderingBoundaryAndLoadStoreOrder as Order;

    let interval = interval.ok_or(Order)?;
    let depth_stencil = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
    if interval.attachment != target || target.image == vk::Image::null() || target.view == vk::ImageView::null()
        || !target.aspects.contains(vk::ImageAspectFlags::DEPTH) || !depth_stencil.contains(target.aspects)
        || interval.first_ordinal > target.bind_ordinal || target.bind_ordinal >= target.draw_ordinal
        || !(interval.first_ordinal..=target.draw_ordinal).contains(&interval.append_from)
    {
        return Err(Order);
    }

    single_sample_no_resolve(interval.samples, interval.resolve_and_copy_drained)?;
    // STORE preserves every bound aspect, including stencil with tests disabled.
    if !interval.current.contains(target.aspects) {
        return Err(Order);
    }

    let mut next = interval.first_ordinal;
    let mut first_due = interval.clears.len();
    for (index, clear) in interval.clears.iter().enumerate() {
        if !(next..target.draw_ordinal).contains(&clear.ordinal) || !clear.checked_payload()
            || clear.image != target.image || clear.backing_generation != target.backing_generation
        {
            return Err(Order);
        }
        next = clear.ordinal + 1;
        match clear.status {
            ClearStatus::Committed if clear.ordinal < interval.append_from => (),
            ClearStatus::Due if clear.ordinal >= interval.append_from => first_due = first_due.min(index),
            _ => return Err(Order),
        }
    }
    Ok(Plan {
        load: vk::AttachmentLoadOp::LOAD,
        store: vk::AttachmentStoreOp::STORE,
        resolve_mode: vk::ResolveModeFlags::NONE,
        resolve_view: vk::ImageView::null(),
        due_clears: &interval.clears[first_due..],
    })
}

pub(super) fn single_sample_no_resolve(samples: Samples, drained: Option<bool>) -> Result<vk::SampleCountFlags, Refusal> {
    let Samples { constructor_selector: Some(selector), view: Some(view), raster: Some(raster) } = samples
    else { return Err(Refusal::SampleCountUnread); };
    // +0x9002bb writes selector 0. +0x1d139df..+0x1d13a41 packs one sample.
    if selector != 0 || view != vk::SampleCountFlags::TYPE_1 || raster != view {
        return Err(Refusal::SampleCountDiffers);
    }
    if drained != Some(true) {
        return Err(Refusal::ReachingAttachmentResolveOperation);
    }
    Ok(view)
}

#[derive(Clone, Copy, Debug)]
pub(super) enum SpotClear {
    None,
    Load,
    Range(vk::ImageSubresourceRange),
}

/// The actual clear range is read in image coordinates. A complete fill
/// can cover a different range than the rendering view.
pub(super) fn spot_clear(area: &super::area::RenderingArea, range: Option<vk::ImageSubresourceRange>) -> SpotClear {
    let Some(range) = range else { return SpotClear::None; };
    if range.base_mip_level == area.mips.start && range.level_count == 1
        && range.base_array_layer == area.slices.start && range.layer_count == area.layers
        && range.aspect_mask == vk::ImageAspectFlags::DEPTH
    {
        SpotClear::Load
    } else {
        SpotClear::Range(range)
    }
}

impl SpotClear {
    pub(super) fn depth_load(self) -> vk::AttachmentLoadOp {
        if matches!(self, Self::Load) { vk::AttachmentLoadOp::CLEAR } else { vk::AttachmentLoadOp::LOAD }
    }

    pub(super) fn attachment(view: vk::ImageView, load: vk::AttachmentLoadOp) -> vk::RenderingAttachmentInfo<'static> {
        vk::RenderingAttachmentInfo::default().image_view(view).image_layout(vk::ImageLayout::GENERAL)
            .load_op(load).store_op(vk::AttachmentStoreOp::STORE).resolve_mode(vk::ResolveModeFlags::NONE)
            .clear_value(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 0.0, stencil: 0 } })
    }
}

impl OrderedClear {
    fn checked_payload(&self) -> bool {
        let range = match self.region {
            ClearRegion::Subresources(range) => range,
            ClearRegion::Rect { range, rect } if rect.extent.width != 0 && rect.extent.height != 0 => range,
            ClearRegion::Rect { .. } => return false,
        };
        let depth = vk::ImageAspectFlags::DEPTH;
        let stencil = vk::ImageAspectFlags::STENCIL;
        let aspects = range.aspect_mask;
        !aspects.is_empty() && (depth | stencil).contains(aspects)
            && aspects.contains(depth) == self.depth_bits.is_some()
            && aspects.contains(stencil) == self.stencil.is_some()
            && (1..vk::REMAINING_MIP_LEVELS).contains(&range.level_count)
            && (1..vk::REMAINING_ARRAY_LAYERS).contains(&range.layer_count)
            && range.base_mip_level.checked_add(range.level_count).is_some()
            && range.base_array_layer.checked_add(range.layer_count).is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    fn target() -> DrawAttachment {
        DrawAttachment {
            draw: Occurrence {
                queue: 0, submit: 2, original_ordinal: 3, accepted_ordinal: 3,
                invocation: 4, replay: 0, packet_offset: 80, expanded_ordinal: 0,
            },
            bind_ordinal: 6,
            draw_ordinal: 12,
            backing_generation: 15,
            image: vk::Image::from_raw(16),
            view: vk::ImageView::from_raw(17),
            aspects: vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
        }
    }

    fn clear(ordinal: u64, status: ClearStatus) -> OrderedClear {
        OrderedClear {
            ordinal,
            backing_generation: target().backing_generation,
            image: target().image,
            region: ClearRegion::Rect {
                range: vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::DEPTH)
                    .base_mip_level(1).level_count(1).base_array_layer(2).layer_count(1),
                rect: vk::Rect2D { offset: vk::Offset2D { x: 3, y: 4 }, extent: vk::Extent2D { width: 5, height: 6 } },
            },
            depth_bits: Some(0.0f32.to_bits()),
            stencil: None,
            status,
        }
    }

    fn interval(clears: &[OrderedClear]) -> CheckedInterval<'_> {
        CheckedInterval {
            attachment: target(),
            first_ordinal: 5,
            append_from: 9,
            samples: Samples {
                constructor_selector: Some(0),
                view: Some(vk::SampleCountFlags::TYPE_1),
                raster: Some(vk::SampleCountFlags::TYPE_1),
            },
            current: target().aspects,
            resolve_and_copy_drained: Some(true),
            clears,
        }
    }

    fn refusal(interval: Option<&CheckedInterval<'_>>, name: &str) {
        assert_eq!(decide(target(), interval).unwrap_err().name(), name);
    }

    #[test]
    fn continuation_keeps_due_clear_positions_ranges_and_values() {
        let clears = [clear(7, ClearStatus::Committed), clear(9, ClearStatus::Due), clear(11, ClearStatus::Due)];
        let plan = decide(target(), Some(&interval(&clears))).unwrap();
        assert_eq!(plan.load, vk::AttachmentLoadOp::LOAD);
        assert_eq!(plan.store, vk::AttachmentStoreOp::STORE);
        assert_eq!(plan.resolve_mode, vk::ResolveModeFlags::NONE);
        assert_eq!(plan.resolve_view, vk::ImageView::null());
        assert!(std::ptr::eq(plan.due_clears, &clears[1..]));
    }

    #[test]
    fn refuses_each_missing_sample_input() {
        let mut checked = interval(&[]);
        let samples = checked.samples;
        for missing in [Samples { constructor_selector: None, ..samples }, Samples { view: None, ..samples },
            Samples { raster: None, ..samples }]
        {
            checked.samples = missing;
            refusal(Some(&checked), "sample_count_unread");
        }
    }

    #[test]
    fn refuses_constructor_view_or_raster_mismatch() {
        let mut checked = interval(&[]);
        let samples = checked.samples;
        let two = Some(vk::SampleCountFlags::TYPE_2);
        for mismatch in [Samples { constructor_selector: Some(1), ..samples }, Samples { view: two, raster: two, ..samples },
            Samples { raster: two, ..samples }]
        {
            checked.samples = mismatch;
            refusal(Some(&checked), "sample_count_differs");
        }
    }

    #[test]
    fn refuses_unread_or_outstanding_resolve_or_copy() {
        let mut checked = interval(&[]);
        for drained in [None, Some(false)] {
            checked.resolve_and_copy_drained = drained;
            refusal(Some(&checked), "reaching_attachment_resolve_operation");
        }
    }

    #[test]
    fn requires_order_from_the_reaching_bind_for_this_draw_and_incarnation() {
        let mut checked = interval(&[]);
        let attachment = checked.attachment;
        let name = "rendering_boundary_and_load_store_order";
        refusal(None, name);
        for foreign in [DrawAttachment { backing_generation: attachment.backing_generation + 1, ..attachment },
            DrawAttachment { view: vk::ImageView::from_raw(90), ..attachment },
            DrawAttachment { draw: Occurrence { replay: 1, ..attachment.draw }, ..attachment }]
        {
            checked.attachment = foreign;
            refusal(Some(&checked), name);
        }
        checked.attachment = attachment;
        checked.first_ordinal = attachment.bind_ordinal + 1;
        refusal(Some(&checked), name);
    }

    #[test]
    fn refuses_stale_depth_or_stencil_even_with_a_due_partial_clear() {
        let clears = [clear(9, ClearStatus::Due)];
        let mut checked = interval(&clears);
        for current in [vk::ImageAspectFlags::DEPTH, vk::ImageAspectFlags::STENCIL] {
            checked.current = current;
            refusal(Some(&checked), "rendering_boundary_and_load_store_order");
        }
    }

    #[test]
    fn refuses_duplicate_moved_incomplete_or_stale_clear() {
        let due = clear(9, ClearStatus::Due);
        let name = "rendering_boundary_and_load_store_order";
        for invalid in [clear(8, ClearStatus::Due), clear(11, ClearStatus::Committed),
            clear(11, ClearStatus::Unresolved), clear(12, ClearStatus::Due),
            OrderedClear { depth_bits: None, ..due },
            OrderedClear { backing_generation: due.backing_generation + 1, ..due },
            OrderedClear { backing_generation: due.backing_generation + 1, ..clear(7, ClearStatus::Committed) }]
        {
            refusal(Some(&interval(&[invalid])), name);
        }
        refusal(Some(&interval(&[due, due])), name);
        refusal(Some(&interval(&[clear(11, ClearStatus::Due), due])), name);
    }

    #[test]
    fn planning_is_read_only_and_resume_keeps_committed_clears_out_of_the_plan() {
        let due = clear(9, ClearStatus::Due);
        let pending = [due];
        let checked = interval(&pending);
        assert!(std::ptr::eq(decide(target(), Some(&checked)).unwrap().due_clears, &pending[..]));
        assert!(std::ptr::eq(decide(target(), Some(&checked)).unwrap().due_clears, &pending[..]));
        let committed = [OrderedClear { status: ClearStatus::Committed, ..due }];
        let resume = CheckedInterval { append_from: 12, ..interval(&committed) };
        let plan = decide(target(), Some(&resume)).unwrap();
        assert!(plan.due_clears.is_empty());
        assert_eq!(plan.load, vk::AttachmentLoadOp::LOAD);
        assert!(std::ptr::eq(resume.clears, &committed[..]));
    }
}
