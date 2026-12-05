//! Projects proved reaching depth-view geometry into dynamic rendering.
//! The caller runs this only on the armed prepare path.
#![allow(dead_code)] // The lead wires the projection into prepare.rs after the lanes merge.

use ash::vk;
use std::ops::Range;

#[derive(Clone, Copy)]
pub(super) struct ViewSelection {
    pub(super) mip_level: u32,
    pub(super) base_layer: u32,
    pub(super) layer_count: u32,
}

#[derive(Clone, Copy)]
pub(super) enum TitleRange {
    Base(Option<ViewSelection>),
    Derived(Option<ViewSelection>),
}

#[derive(Clone, Copy)]
pub(super) struct GameView {
    /// Checked extent of the selected mip of the reaching depth owner.
    pub(super) extent: Option<vk::Extent2D>,
    /// Checked base range or normalized parent/mip/slice/face selection,
    /// expressed in the retained image's mip and array-layer coordinates.
    pub(super) range: TitleRange,
}

#[derive(Clone, Copy)]
pub(super) struct NativeView {
    /// Selected-mip extent from the retained allocation.
    pub(super) extent: Option<vk::Extent2D>,
    /// Exact subresource range of the retained attachment view.
    pub(super) range: Option<vk::ImageSubresourceRange>,
}

#[derive(Debug, Eq, PartialEq)]
pub(super) struct RenderingArea {
    pub(super) area: vk::Rect2D,
    pub(super) mips: Range<u32>,
    pub(super) slices: Range<u32>,
    pub(super) layers: u32,
    pub(super) view_mask: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum AreaRefusal {
    EffectiveAreaFromBoundSubresources,
    BaseViewTitleRange,
    TargetViewDerived,
}

impl AreaRefusal {
    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::EffectiveAreaFromBoundSubresources => "effective_area_from_bound_subresources",
            Self::BaseViewTitleRange => "base_view_title_range",
            Self::TargetViewDerived => "target_view_derived",
        }
    }
}

/// The caller proves the game selection reaches this DRAW and joins it to
/// this exact retained view. Scissor and clear bounds have their own paths.
pub(super) fn project(game: GameView, native: NativeView) -> Result<RenderingArea, AreaRefusal> {
    use AreaRefusal::*;
    let selected = match game.range {
        TitleRange::Base(range) => range.ok_or(BaseViewTitleRange)?,
        TitleRange::Derived(range) => range.ok_or(TargetViewDerived)?,
    };
    let extent = game.extent.ok_or(EffectiveAreaFromBoundSubresources)?;
    let native_extent = native.extent.ok_or(EffectiveAreaFromBoundSubresources)?;
    let native_range = native.range.ok_or(EffectiveAreaFromBoundSubresources)?;
    if extent.width == 0 || extent.height == 0 || extent != native_extent
        || selected.layer_count != 1
        || native_range.base_mip_level != selected.mip_level || native_range.level_count != 1
        || native_range.base_array_layer != selected.base_layer
        || native_range.layer_count != selected.layer_count
    {
        return Err(EffectiveAreaFromBoundSubresources);
    }
    let mip_end = selected.mip_level.checked_add(1).ok_or(EffectiveAreaFromBoundSubresources)?;
    let layer_end = selected.base_layer.checked_add(1).ok_or(EffectiveAreaFromBoundSubresources)?;
    Ok(RenderingArea {
        area: vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent },
        mips: selected.mip_level..mip_end,
        slices: selected.base_layer..layer_end,
        layers: 1,
        view_mask: 0,
    })
}

pub(super) fn project_spot(game: GameView, native: NativeView, key: crate::gpu::images::ImageKey)
    -> Result<RenderingArea, AreaRefusal>
{
    use AreaRefusal::EffectiveAreaFromBoundSubresources as BadArea;
    let area = project(game, native)?;
    let mip = area.mips.start;
    let aspects = crate::gpu::images::aspects(key.format);
    if key.ty3d || key.width == 0 || key.height == 0 || area.mips.end > key.levels || area.slices.end > key.layers
        || !aspects.contains(vk::ImageAspectFlags::DEPTH)
        || native.range.is_none_or(|range| range.aspect_mask != aspects)
        || area.area.extent.width != key.width.checked_shr(mip).ok_or(BadArea)?.max(1)
        || area.area.extent.height != key.height.checked_shr(mip).ok_or(BadArea)?.max(1)
    {
        return Err(BadArea);
    }
    Ok(area)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matching(mip_level: u32, base_layer: u32) -> (GameView, NativeView) {
        let extent = Some(vk::Extent2D { width: 320, height: 180 });
        let selection = ViewSelection { mip_level, base_layer, layer_count: 1 };
        let game = GameView { extent, range: TitleRange::Derived(Some(selection)) };
        let native = NativeView {
            extent,
            range: Some(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::DEPTH,
                base_mip_level: mip_level,
                level_count: 1,
                base_array_layer: base_layer,
                layer_count: 1,
            }),
        };
        (game, native)
    }

    #[test]
    fn projects_the_selected_mip_and_layer() {
        let (game, native) = matching(2, 7);
        assert_eq!(project(game, native), Ok(RenderingArea {
            area: vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D { width: 320, height: 180 },
            },
            mips: 2..3,
            slices: 7..8,
            layers: 1,
            view_mask: 0,
        }));
    }

    #[test]
    fn keeps_an_existing_single_layer_base_geometry() {
        let (mut game, native) = matching(0, 0);
        game.range = TitleRange::Base(Some(ViewSelection {
            mip_level: 0, base_layer: 0, layer_count: 1,
        }));
        let existing = RenderingArea {
            area: vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: game.extent.unwrap() },
            mips: 0..1,
            slices: 0..1,
            layers: 1,
            view_mask: 0,
        };
        assert_eq!(project(game, native), Ok(existing));
    }

    #[test]
    fn refuses_unread_base_range() {
        let (mut game, native) = matching(0, 0);
        game.range = TitleRange::Base(None);
        assert_eq!(project(game, native).unwrap_err().name(), "base_view_title_range");
    }

    #[test]
    fn refuses_unread_derived_range() {
        let (mut game, native) = matching(2, 7);
        game.range = TitleRange::Derived(None);
        assert_eq!(project(game, native).unwrap_err().name(), "target_view_derived");
    }

    #[test]
    fn refuses_unread_area_inputs() {
        let (game, native) = matching(2, 7);
        for (game, native) in [
            (GameView { extent: None, ..game }, native),
            (game, NativeView { extent: None, ..native }),
            (game, NativeView { range: None, ..native }),
        ] {
            assert_eq!(project(game, native).unwrap_err().name(), "effective_area_from_bound_subresources");
        }
    }

    #[test]
    fn refuses_extent_or_subresource_mismatch() {
        let (game, native) = matching(2, 7);
        let range = native.range.unwrap();
        let wrong_extent = vk::Extent2D { width: 321, height: 180 };
        let reason = Err(AreaRefusal::EffectiveAreaFromBoundSubresources);
        assert_eq!(project(game, NativeView { extent: Some(wrong_extent), ..native }), reason);
        for range in [
            vk::ImageSubresourceRange { base_mip_level: 3, ..range },
            vk::ImageSubresourceRange { level_count: 2, ..range },
            vk::ImageSubresourceRange { base_array_layer: 8, ..range },
            vk::ImageSubresourceRange { layer_count: 80, ..range },
        ] {
            assert_eq!(project(game, NativeView { range: Some(range), ..native }), reason);
        }
    }

    #[test]
    fn refuses_even_a_matching_wider_view() {
        let (mut game, mut native) = matching(2, 7);
        game.range = TitleRange::Derived(Some(ViewSelection { mip_level: 2, base_layer: 7, layer_count: 4 }));
        native.range.as_mut().unwrap().layer_count = 4;
        assert_eq!(project(game, native), Err(AreaRefusal::EffectiveAreaFromBoundSubresources));
    }

    #[test]
    fn refuses_empty_extents_and_overflowing_ranges() {
        let (mut game, mut native) = matching(2, 7);
        let empty = Some(vk::Extent2D { width: 0, height: 180 });
        game.extent = empty;
        native.extent = empty;
        let reason = Err(AreaRefusal::EffectiveAreaFromBoundSubresources);
        assert_eq!(project(game, native), reason);
        for (mip, layer) in [(u32::MAX, 7), (2, u32::MAX)] {
            let (game, native) = matching(mip, layer);
            assert_eq!(project(game, native), reason);
        }
    }
}
