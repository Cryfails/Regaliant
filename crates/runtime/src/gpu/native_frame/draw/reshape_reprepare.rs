//! A draw whose fetched surface was replaced before its uses were declared (`surface_used_after_reshape`).
//!
//! `prepare_group` fetches the targets and textures of a draw one by one. A later fetch (or another queue's call) can replace the surface an
//! earlier fetch of the same draw holds: the store buries the old image and keeps the replacement with the old image's contents, and the
//! recorder refuses a use of the buried handle by name (`imagelife::Refuse::Buried`). The handle is stale, the surface is not lost: the draw
//! is prepared again and every fetch returns the store's current image and view. Nothing is marked recorded, no pixels are made.
//!
//! One more preparation is not always enough: another queue can replace the surface again while the draw is prepared (two queues taking one
//! image from each other). The draw is prepared again until the fetch is stable (`settle`), at most `REPREPARE_MAX` times (the bound of
//! `live::CARRY_MAX`, the same bound the live carry loops keep), each preparation counted. A draw still reshaped after the last try is
//! refused by its own name, `surface_used_after_reshape`, and counted as unsettled.

use super::vk;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// The most preparations of one draw after a reshape. The value of `live::CARRY_MAX` (private to `live`, so repeated here).
#[allow(dead_code)] // Used by `settle`, which the draw's prepare site calls (draw.rs, FW2).
pub(super) const REPREPARE_MAX: usize = 64;

static REPREPARED: AtomicU64 = AtomicU64::new(0);
static UNSETTLED: AtomicU64 = AtomicU64::new(0);

/// (preparations made again after a reshape, draws still reshaped after `REPREPARE_MAX` tries) since the process began.
#[allow(dead_code)] // Read by the run's statistics row.
pub(in crate::gpu::native_frame) fn counts() -> (u64, u64) {
    (REPREPARED.load(Ordering::Relaxed), UNSETTLED.load(Ordering::Relaxed))
}

/// Whether the draw is prepared again after `begun`: the group's preparation was refused because a handle it fetched was buried. `settle` asks
/// of every result, up to `REPREPARE_MAX` preparations.
pub(super) fn asked(begun: &Result<vk::CommandBuffer, &'static str>) -> bool {
    matches!(begun, Err(why) if *why == super::super::imagelife::USED_AFTER_RESHAPE)
}

/// Prepare the draw again while `begun` is a reshape refusal, until a preparation is not one or `REPREPARE_MAX` tries are spent. `again` is
/// the whole preparation (the caller ends its refill watch first, as for the feedback remake). Any result that is not the reshape refusal is
/// returned as it came, so the first try that is stable, refused by another name or recorded ends the loop. After the last try the result
/// is the reshape refusal itself: the draw's own named stop. Nothing is asked of a result that is not a reshape refusal: no cost on the
/// ordinary path.
#[allow(dead_code)] // The prepare site in draw.rs (FW2) replaces its single `asked` re-prepare with this.
pub(super) fn settle(
    mut begun: Result<vk::CommandBuffer, &'static str>, mut again: impl FnMut() -> Result<vk::CommandBuffer, &'static str>,
) -> Result<vk::CommandBuffer, &'static str> {
    let mut tries = 0;
    while asked(&begun) {
        if tries == REPREPARE_MAX {
            UNSETTLED.fetch_add(1, Ordering::Relaxed);
            note_unsettled();
            break;
        }
        tries += 1;
        REPREPARED.fetch_add(1, Ordering::Relaxed);
        begun = again();
    }
    begun
}

/// One capped line for a draw that was still reshaped after every try (never expected).
#[allow(dead_code)]
fn note_unsettled() {
    static LINES: AtomicUsize = AtomicUsize::new(0);
    if LINES.fetch_add(1, Ordering::Relaxed) < 8 {
        crate::info!("NFRAME LIVE surface_used_after_reshape unsettled after {REPREPARE_MAX} preparations (the draw is refused by this name)");
    }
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

    const RESHAPED: Result<vk::CommandBuffer, &'static str> = Err(super::super::super::imagelife::USED_AFTER_RESHAPE);

    /// N22-K9: a draw reshaped again by the preparation that followed is prepared again, until a preparation is stable. The result is that one.
    #[test]
    fn a_draw_is_prepared_again_until_the_fetch_is_stable() {
        for reshaped in [1usize, 2, 3, 10, REPREPARE_MAX - 1, REPREPARE_MAX] {
            let mut calls = 0;
            let done = settle(RESHAPED, || {
                calls += 1;
                if calls < reshaped { RESHAPED } else { Ok(vk::CommandBuffer::null()) }
            });
            assert_eq!(done, Ok(vk::CommandBuffer::null()), "{reshaped}");
            assert_eq!(calls, reshaped, "{reshaped}");
        }
    }

    /// The bound: a draw reshaped by every try is prepared `REPREPARE_MAX` times and then refused by the reshape name, as before the loop existed.
    #[test]
    fn a_draw_reshaped_by_every_try_stops_at_the_bound_by_its_own_name() {
        let mut calls = 0;
        let done = settle(RESHAPED, || { calls += 1; RESHAPED });
        assert_eq!(done, RESHAPED);
        assert_eq!(calls, REPREPARE_MAX);
    }

    /// Must change nothing: a draw that is prepared, or refused by any other name, is not prepared again, and one reshape followed by another
    /// refusal ends there with that refusal.
    #[test]
    fn every_other_outcome_is_returned_with_no_preparation() {
        let ok = Ok(vk::CommandBuffer::null());
        for first in [ok, Err(refusal::TEXTURE_IS_TARGET), Err(refusal::FEEDBACK_REMAKE), Err(super::super::super::images::name::SURFACE_GROWN_IN_FETCH)] {
            let mut calls = 0;
            assert_eq!(settle(first, || { calls += 1; RESHAPED }), first);
            assert_eq!(calls, 0);
        }
        let mut calls = 0;
        let done = settle(RESHAPED, || { calls += 1; Err(refusal::TEXTURE_IS_TARGET) });
        assert_eq!((done, calls), (Err(refusal::TEXTURE_IS_TARGET), 1));
    }
}
