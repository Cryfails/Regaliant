//! Tests of `sgprring.rs`: where a block is placed in the ring and when the ring or the window refuses it.

use super::*;

const RING: u64 = SGPR_RING_BYTES;
const WINDOW: Option<u64> = Some(SGPR_WINDOW_BYTES);

#[test]
fn the_sizes_are_the_translators_window_and_the_engines_ring() {
    assert_eq!(SGPR_WINDOW_BYTES, 65536);
    assert_eq!(SGPR_WINDOW_BYTES, 4 * u64::from(rdna::translate::SGPR_WINDOW_DWORDS));
    assert_eq!(SGPR_RING_BYTES, 16 * 1024 * 1024);
    assert_eq!(SGPR_ALIGN, 256);
}

#[test]
fn a_block_that_fits_is_placed_aligned_to_256() {
    // The next 256-byte boundary at or after what is used.
    for (used, at) in [(0, 0), (1, 256), (255, 256), (256, 256), (257, 512), (4096, 4096), (4100, 4352)] {
        assert_eq!(place(used, 64, RING, WINDOW), Ok(at), "{used}");
    }
    // The window (a block of exactly 64 KiB) and the ring's last block (ending at the ring's end) fit.
    assert_eq!(place(0, SGPR_WINDOW_BYTES, RING, WINDOW), Ok(0));
    assert_eq!(place(RING - 256, 256, RING, WINDOW), Ok(RING - 256));
    // An empty block fits where it is placed.
    assert_eq!(place(300, 0, RING, WINDOW), Ok(512));
    // A block bound by no window (the host ring) is held to the ring only.
    assert_eq!(place(0, SGPR_WINDOW_BYTES + 4, RING, None), Ok(0));
}

#[test]
fn one_byte_over_the_ring_or_the_window_refuses_sgpr_ring_full() {
    // The window: one byte over (in a ring that has the room).
    assert_eq!(place(0, SGPR_WINDOW_BYTES + 1, RING, WINDOW), Err("sgpr_ring_full"));
    // The ring: one byte past its end, from an aligned place and from one that rounds up.
    assert_eq!(place(RING - 256, 257, RING, WINDOW), Err("sgpr_ring_full"));
    assert_eq!(place(RING - 255, 1, RING, WINDOW), Err("sgpr_ring_full"));
    assert_eq!(place(RING, 1, RING, WINDOW), Err("sgpr_ring_full"));
    assert_eq!(place(RING - 256, 257, RING, None), Err("sgpr_ring_full"));
    // Arithmetic that would wrap is a refusal, not a panic or a wrong place.
    assert_eq!(place(u64::MAX, 1, RING, None), Err("sgpr_ring_full"));
    assert_eq!(place(256, u64::MAX, RING, None), Err("sgpr_ring_full"));
    // The refusal is the compute path's one name.
    assert_eq!(super::refusal::SGPR_RING_FULL, "sgpr_ring_full");
}
