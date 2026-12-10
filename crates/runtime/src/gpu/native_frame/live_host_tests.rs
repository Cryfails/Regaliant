//! `LiveHost` against ordinary memory (no game, no GPU): the guest words the command processor reads and writes in place (labels, timestamps, the
//! words a wait polls) are read and written as volatile, unaligned dwords and qwords, little endian as the guest's x86-64 memory is, and a write
//! touches only its own four or eight bytes. The other tests of the walk run on `SparseHost`, so this is the only test of these four methods.
//!
//! No new rule; test code only, no cost in the frame path. `Host` (effects.rs): `rd32`, `rd64`, `wr32`, `wr64` ("unaligned too: register-pair tables
//! may sit at any address"), `copy` ("as memmove does").

use super::effects::{Host, LiveHost};

const GUARD: u8 = 0xEE;

/// A buffer of guard bytes and its address.
fn buffer() -> Vec<u8> {
    vec![GUARD; 64]
}

#[test]
fn live_host_reads_unaligned_dwords_and_qwords_little_endian() {
    let host = LiveHost::new();
    let mut mem = buffer();
    mem[1..10].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 9]);
    let at = mem.as_ptr() as u64;
    // Unaligned (offset 1, 2, 3 from the buffer) and the dword at an aligned offset of the same bytes.
    assert_eq!(host.rd32(at + 1), 0x0403_0201);
    assert_eq!(host.rd32(at + 2), 0x0504_0302);
    assert_eq!(host.rd32(at + 3), 0x0605_0403);
    assert_eq!(host.rd64(at + 1), 0x0807_0605_0403_0201);
    assert_eq!(host.rd64(at + 2), 0x0908_0706_0504_0302);
    // Reading changes nothing.
    assert_eq!(&mem[..11], &[GUARD, 1, 2, 3, 4, 5, 6, 7, 8, 9, GUARD]);
}

#[test]
fn live_host_writes_only_its_own_bytes_at_every_alignment() {
    let host = LiveHost::new();
    for offset in 0..8u64 {
        let mut mem = buffer();
        let at = mem.as_mut_ptr() as u64 + 8 + offset;
        let start = 8 + offset as usize;
        // wr32: four bytes, little endian.
        host.wr32(at, 0x1122_3344);
        assert_eq!(&mem[start..start + 4], &0x1122_3344u32.to_le_bytes(), "offset {offset}");
        assert_eq!(host.rd32(at), 0x1122_3344, "offset {offset}");
        assert!(mem[..start].iter().chain(&mem[start + 4..]).all(|&b| b == GUARD), "wr32 touched a neighbour at offset {offset}");
        // wr64 over it: eight bytes; the dword read back at the same address and at +4 are its halves.
        host.wr64(at, 0x8877_6655_4433_2211);
        assert_eq!(&mem[start..start + 8], &0x8877_6655_4433_2211u64.to_le_bytes(), "offset {offset}");
        assert_eq!((host.rd64(at), host.rd32(at), host.rd32(at + 4)), (0x8877_6655_4433_2211, 0x4433_2211, 0x8877_6655), "offset {offset}");
        assert!(mem[..start].iter().chain(&mem[start + 8..]).all(|&b| b == GUARD), "wr64 touched a neighbour at offset {offset}");
    }
}

#[test]
fn live_host_copy_is_a_memmove() {
    let host = LiveHost::new();
    let mut mem = buffer();
    mem[8..16].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
    let base = mem.as_mut_ptr() as u64;
    // Forwards over itself (the destination starts inside the source), then backwards.
    host.copy(base + 10, base + 8, 8);
    assert_eq!(&mem[8..18], &[1, 2, 1, 2, 3, 4, 5, 6, 7, 8]);
    host.copy(base + 8, base + 10, 8);
    assert_eq!(&mem[8..18], &[1, 2, 3, 4, 5, 6, 7, 8, 7, 8]);
    assert!(mem[..8].iter().chain(&mem[18..]).all(|&b| b == GUARD));
}
