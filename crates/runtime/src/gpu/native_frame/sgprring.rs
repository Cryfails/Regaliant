//! The compute path's per-frame ring of SGPR blocks: where a block is placed, and when the ring or a block's window refuses it.
//!
//! One block per dispatch is copied into the ring at an offset aligned to [`SGPR_ALIGN`] (256 bytes, at least what a uniform or
//! storage buffer offset may need: `minUniformBufferOffsetAlignment` and `minStorageBufferOffsetAlignment` are at most 256 in the
//! limits table). A block is bound as a uniform buffer range, which the device limits to `maxUniformBufferRange` (minimum 16384
//! bytes): the block window is [`SGPR_WINDOW_BYTES`] (the translator's `SGPR_WINDOW_DWORDS`, 64 KiB), and a device whose range is
//! below it is stopped by name when the ring is made (`offer::Offer::sgpr_window_refusal`), never given a clipped window.
//!
//! Cost: [`place`] is a few integer operations, once per dispatch (the same check the dispatch made inline before).

use super::compute::refusal;
pub use crate::gpu::offer::SGPR_WINDOW_BYTES;

/// The bytes of the device ring (one per frame, reset when the frame starts over).
pub const SGPR_RING_BYTES: u64 = 16 << 20;
/// The alignment of a block's place in the ring.
pub const SGPR_ALIGN: u64 = 256;

/// Where a block of `bytes` goes in a ring of `ring_bytes` of which `used` are taken: the next [`SGPR_ALIGN`] boundary at or after
/// `used`. Refused by `sgpr_ring_full` when the block would end past the ring, or (`window` is the largest block one binding may
/// hold, None where the block is not bound as a uniform range) when it is larger than the window.
pub fn place(used: u64, bytes: u64, ring_bytes: u64, window: Option<u64>) -> Result<u64, &'static str> {
    let at = used.checked_next_multiple_of(SGPR_ALIGN).ok_or(refusal::SGPR_RING_FULL)?;
    if at.checked_add(bytes).is_none_or(|end| end > ring_bytes) || window.is_some_and(|w| bytes > w) {
        return Err(refusal::SGPR_RING_FULL);
    }
    Ok(at)
}

#[cfg(test)]
#[path = "sgprring_tests.rs"]
mod sgprring_tests;
