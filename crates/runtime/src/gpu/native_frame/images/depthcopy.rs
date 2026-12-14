//! Buffer copies of a depth or stencil plane on a live compute queue (piece fixlive8c): a copy of a depth or stencil aspect into an image, or out of one, is
//! graphics-only work.
//!
//! Vulkan: VUID-vkCmdCopyBufferToImage-commandBuffer-07739 and VUID-vkCmdCopyImageToBuffer-commandBuffer-10216 (without the maintenance10 feature, a pool whose
//! queue family does not support VK_QUEUE_GRAPHICS_BIT: the `aspectMask` of every region "must not be VK_IMAGE_ASPECT_DEPTH_BIT or VK_IMAGE_ASPECT_STENCIL_BIT").
//! The PS5 has no queue split; the PC way is the graphics side batch of `submit::side`, the same handoff the map work of fixlive8 and the other graphics-only work
//! of fixlive8b use: a scope (`scoped`) around the copy's whole function, a gate that asks the offer before anything is recorded (`gate`, the named refusal
//! `image_depth_plane_buffer_copy_graphics_queue` where the device offers none), and `open`, right before the first image or buffer use of the copy, which opens the
//! batch on a live compute queue. A graphics queue and a replay recorder: the gate passes, `open` is `graphics_queue()`, nothing opens, the order of calls is
//! the old one.
//!
//! Cost: a scope is two trait calls (a counter each way) per call of the wrapped function. A compute queue that copies a depth or stencil plane pays one early
//! batch close, one command buffer on a graphics pool and one `vkQueueSubmit2` on the graphics family's second queue per scope (`submit::side`); any other call pays nothing.

use super::*;

/// The named refusal: a depth or stencil plane's buffer copy on a live compute queue whose device offers no graphics side batch.
pub(super) const QUEUE: &str = name::IMAGE_PLANE_BUFFER_QUEUE;

/// Whether `aspect` holds a depth or stencil plane: its buffer copies need a graphics pool.
pub(super) fn is_plane(aspect: vk::ImageAspectFlags) -> bool {
    aspect.intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL)
}

/// The gate: the copy can be recorded now or in a graphics side batch, else the named refusal, before anything is recorded.
pub(super) fn gate(rec: &dyn Recorder) -> Result<(), &'static str> {
    if rec.graphics_work_offered() { Ok(()) } else { Err(QUEUE) }
}

/// Makes the copy recordable (`Recorder::graphics_work`: on a live compute queue, inside a scope, opens the side batch). Err: the queue's own failure, else the
/// named refusal.
pub(super) fn open(rec: &mut dyn Recorder) -> Result<(), &'static str> {
    if rec.graphics_work() { Ok(()) } else { Err(rec.failed().unwrap_or(QUEUE)) }
}

/// Runs `work` inside a graphics side batch scope (`Recorder::side_scope_begin` and `side_scope_end`): nested scopes join the outermost one's batch; the work's
/// refusal wins, else the close's.
pub(super) fn scoped<T>(io: &mut Io<'_>, work: impl FnOnce(&mut Io<'_>) -> Result<T, &'static str>) -> Result<T, &'static str> {
    io.rec.side_scope_begin();
    let done = work(&mut *io);
    let closed = io.rec.side_scope_end();
    match (done, closed) {
        (Ok(v), Ok(())) => Ok(v),
        (Err(why), _) | (Ok(_), Err(why)) => Err(why),
    }
}
