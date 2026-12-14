//! A draw whose fetched surface was replaced before its uses were declared (`surface_used_after_reshape`).
//!
//! `prepare_group` fetches the targets and textures of a draw one by one. A later fetch (or another queue's call) can replace the surface an
//! earlier fetch of the same draw holds: the store buries the old image and keeps the replacement with the old image's contents, and the
//! recorder refuses a use of the buried handle by name (`imagelife::Refuse::Buried`). The handle is stale, the surface is not lost: the draw
//! is prepared once more and every fetch returns the store's current image and view. Nothing is marked recorded, no pixels are made, and a
//! second refusal is the draw's own named refusal.

use super::vk;

/// Whether the draw is prepared again after `begun`: the group's preparation was refused because a handle it fetched was buried. The caller
/// asks once per refusal and does not ask again of the second result.
pub(super) fn asked(begun: &Result<vk::CommandBuffer, &'static str>) -> bool {
    matches!(begun, Err(why) if *why == super::super::imagelife::USED_AFTER_RESHAPE)
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::refusal;

    #[test]
    fn a_buried_handle_is_prepared_again() {
        assert!(asked(&Err(super::super::super::imagelife::USED_AFTER_RESHAPE)));
    }

    #[test]
    fn every_other_outcome_is_left_as_it_is() {
        assert!(!asked(&Ok(vk::CommandBuffer::null())));
        assert!(!asked(&Err(refusal::TEXTURE_IS_TARGET)));
        assert!(!asked(&Err(refusal::FEEDBACK_REMAKE)));
        assert!(!asked(&Err(super::super::super::images::name::SURFACE_GROWN_IN_FETCH)));
    }
}
