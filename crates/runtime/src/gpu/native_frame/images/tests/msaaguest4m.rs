//! The fused multisample guest kernels (fixm6alias4m, ALIAS-12K and 12W): the address rule the kernels compute from `MsaaLayout::plane_words`
//! equals the layout's own offset for every element size, sample count, slice and sample, the byte rules of the store (bytes outside the window read
//! as zero) and of the load (bytes outside the window are never written) written out as the kernels compute them, and the window of a cell. The
//! SPIR-V itself is run by `devalias4m` (device test) and parsed by the kernels' own tests (`rdna --pkg`, `msaa_guest`). No device here.

use super::*;
use crate::gpu::native_frame::detile::{MsaaLayout, SurfaceDesc};
use crate::gpu::native_frame::images::msaaimg::{self, Fill, GuestJob};
use crate::gpu::native_frame::images::refill::{Cell, Route};

const FMT: [u16; 5] = [1, 14, 56, 64, 77];

fn desc(sw: u32, el: usize, w: u32, h: u32, slices: u32) -> SurfaceDesc {
    SurfaceDesc { sw_mode: sw, format: FMT[el], width: w, height: h, levels: 1, slices, linear_pitch: None }
}

/// The address `rdna::kernels::msaa_guest_store` and `msaa_guest_load` compute for the element (x, y): block `((y >> lh) * pitch + (x >> lw)) << block_log2`,
/// plus the XOR over address bits i of the parity of `(x | y << 16) & mask_i`, XOR the slice word (the pattern's slice and sample terms). u32 arithmetic.
fn kernel_offset(w: &[u32; 28], x: u32, y: u32) -> u32 {
    let (pitch, shifts, zxor) = (w[5], w[6], w[8]);
    let (bl, lw, lh) = (shifts & 0xFF, (shifts >> 8) & 0xFF, (shifts >> 16) & 0xFF);
    let blk = (((y >> lh).wrapping_mul(pitch)).wrapping_add(x >> lw)) << bl;
    let xy = x | y << 16;
    let inner = (0..16).fold(0u32, |o, i| o | ((w[12 + i] & xy).count_ones() & 1) << i);
    blk.wrapping_add(inner ^ zxor)
}

/// The address of sample `s` of the element (x, y) as the compute kernels compute it from the words of `MsaaLayout::plane_words_all`: the sample 0 offset XOR the
/// address bits of the sample index bits (words 0, 3 and 4).
fn all_sample_offset(w: &[u32; 28], x: u32, y: u32, s: u32) -> u32 {
    kernel_offset(w, x, y) ^ (0..3).filter(|j| s >> j & 1 == 1).fold(0, |a, j| a ^ w[[0, 3, 4][j]])
}

/// The kernel's `masked_word`: the dword at `d` (a multiple of 4) of `guest` (a layer's bytes, byte 0 first) with the bytes outside [lo, hi) zero.
fn masked_word(guest: &[u8], d: u32, lo: u32, hi: u32) -> u32 {
    let (b0, b1) = (lo.max(d), hi.min(d + 4));
    if b0 >= b1 {
        return 0;
    }
    let n = (b1 - b0) * 8;
    let m = (u32::MAX >> (32 - n)) << ((b0 - d) * 8);
    let v = u32::from_le_bytes(guest[d as usize..d as usize + 4].try_into().unwrap());
    v & m
}

/// The texel `msaa_guest_store` writes for the element at `off`: up to four dwords, an element of 1 or 2 bytes in the low bits of the first.
fn store_texel(guest: &[u8], off: u32, elog: u32, lo: u32, hi: u32) -> [u32; 4] {
    let w0 = masked_word(guest, off & !3, lo, hi);
    let part = w0 >> ((off & 3) * 8);
    let v0 = match elog { 0 => part & 0xFF, 1 => part & 0xFFFF, _ => w0 };
    let mut t = [v0, 0, 0, 0];
    for (j, needs) in [(1u32, 3u32), (2, 4), (3, 4)] {
        if elog >= needs {
            t[j as usize] = masked_word(guest, off + 4 * j, lo, hi);
        }
    }
    t
}

/// What `msaa_guest_load` writes for a texel at `off`: the (byte offset, value) of every store, a whole aligned dword inside [lo, hi) as a dword and
/// every other byte inside it by itself.
fn load_stores(texel: [u32; 4], off: u32, elog: u32, lo: u32, hi: u32) -> Vec<(u32, u8)> {
    let mut out = Vec::new();
    let inside = |a: u32| a >= lo && a < hi;
    if elog >= 2 {
        for (j, needs) in [(0u32, 2u32), (1, 3), (2, 4), (3, 4)] {
            if elog < needs {
                continue;
            }
            let a = off + 4 * j;
            for b in 0..4 {
                if (a % 4 == 0 && a >= lo && a + 4 <= hi) || inside(a + b) {
                    out.push((a + b, (texel[j as usize] >> (8 * b)) as u8));
                }
            }
        }
    } else {
        if inside(off) {
            out.push((off, texel[0] as u8));
        }
        if elog == 1 && inside(off + 1) {
            out.push((off + 1, (texel[0] >> 8) as u8));
        }
    }
    out
}

fn bytes(n: usize, seed: u32) -> Vec<u8> {
    let mut x = seed | 1;
    (0..n).map(|_| { x ^= x << 13; x ^= x >> 17; x ^= x << 5; (x >> 8) as u8 }).collect()
}

/// The address the kernels compute is the layout's own for every element size the layout takes (1 to 16 bytes), 2, 4 and 8 samples, mode 24 and 27,
/// array slices 0 to 3, every sample, on a small odd extent (all pixels) and on 1920 x 1080 (sampled pixels).
#[test]
fn msaa_guest_address_is_the_layout_rule() {
    for (sw, el, frags) in [(27u32, 0usize, 2u32), (27, 1, 4), (27, 2, 8), (27, 3, 4), (27, 4, 2), (27, 4, 8), (24, 0, 8), (24, 1, 4), (24, 2, 2), (24, 2, 8)] {
        for (w, h) in [(37u32, 23u32), (1920, 1080)] {
            let why = format!("mode {sw} elem {el} frags {frags} {w}x{h}");
            let l = MsaaLayout::for_game(&desc(sw, el, w, h, 4), frags).unwrap();
            for z in 0..4u32 {
                let all = l.plane_words_all(z, 0, l.slice_size).unwrap_or_else(|| panic!("{why}: no all-samples words"));
                assert_eq!((all[7], all[9], all[10]), (frags, 0, l.slice_size as u32), "{why}");
                for s in 0..frags {
                    let words = l.plane_words(s, z, 0, l.slice_size).unwrap_or_else(|| panic!("{why}"));
                    let step = if w == 37 { 1 } else { 997 };
                    for i in (0..w * h).step_by(step) {
                        let (x, y) = (i % w, i / w);
                        assert_eq!(u64::from(kernel_offset(&words, x, y)), l.offset(z, x, y, s) - u64::from(z) * l.slice_size, "{why} ({x},{y}) slice {z} sample {s}");
                        assert_eq!(u64::from(all_sample_offset(&all, x, y, s)), l.offset(z, x, y, s) - u64::from(z) * l.slice_size, "{why} all-samples words ({x},{y}) slice {z} sample {s}");
                    }
                }
            }
        }
    }
}

/// The store's texel is the guest's bytes of the element with the bytes outside the window zero, and the load stores exactly the bytes inside the
/// window (a window cutting an element in two included): over every element size, with a window that is the whole layer, one that cuts the layer in
/// the middle of an element, and one empty of every element of the first row.
#[test]
fn msaa_guest_kernels_move_the_windows_bytes_and_no_others() {
    for (sw, el, frags) in [(27u32, 0usize, 4u32), (27, 1, 2), (27, 2, 4), (27, 3, 4), (27, 4, 2)] {
        let l = MsaaLayout::for_game(&desc(sw, el, 37, 23, 1), frags).unwrap();
        let guest = bytes(l.slice_size as usize + 64, 0x1234 + el as u32);
        let ss = l.slice_size as u32;
        let elog = el as u32;
        for (lo, hi) in [(0u32, ss), (ss / 3 + 1, ss - ss / 5 - 3), (5, 6)] {
            let all = l.plane_words_all(0, u64::from(lo), u64::from(hi)).unwrap();
            for s in 0..frags {
                for y in 0..23u32 {
                    for x in 0..37u32 {
                        let off = all_sample_offset(&all, x, y, s);
                        assert_eq!(u64::from(off), l.offset(0, x, y, s));
                        let n = 1u32 << elog;
                        // The expected texel: the element's bytes, those outside [lo, hi) zero.
                        let mut want = [0u8; 16];
                        for b in 0..n {
                            let a = off + b;
                            if a >= lo && a < hi {
                                want[b as usize] = guest[a as usize];
                            }
                        }
                        let got = store_texel(&guest, off, elog, lo, hi);
                        let mut got_bytes = [0u8; 16];
                        for (j, d) in got.iter().enumerate() {
                            got_bytes[4 * j..4 * j + 4].copy_from_slice(&d.to_le_bytes());
                        }
                        assert_eq!(got_bytes[..n as usize], want[..n as usize], "store: mode {sw} elem {el} window {lo}..{hi} sample {s} ({x},{y})");
                        // The load puts those bytes back in the guest and no others.
                        let stores = load_stores(got, off, elog, lo, hi);
                        for &(a, v) in &stores {
                            assert!(a >= lo && a < hi, "load wrote byte {a} outside {lo}..{hi}");
                            assert_eq!(v, guest[a as usize], "load byte {a}");
                        }
                        let stored: Vec<u32> = stores.iter().map(|s| s.0).collect();
                        let must: Vec<u32> = (off..off + n).filter(|a| *a >= lo && *a < hi).collect();
                        let mut sorted = stored.clone();
                        sorted.sort_unstable();
                        sorted.dedup();
                        assert_eq!(sorted, must, "load: bytes of the element inside the window, mode {sw} elem {el} window {lo}..{hi}");
                    }
                }
            }
        }
    }
}

fn cell(level: u32, window: (u64, u64)) -> Cell {
    Cell { level, layer: 0, window, route: Route::Device }
}

/// A cell of a multisampled image is served over the window the ledger owes: the window inside the layer is served (any start, any length), a level
/// other than 0 is the named refusal (VUID-VkImageCreateInfo-samples-02257: no such cell exists), and so is an empty window or one past the layer.
#[test]
fn msaa_window_cells_are_served() {
    let ss = 1u64 << 20;
    for window in [(0, ss), (0, 4096), (4096, ss), (4097, ss - 3), (ss - 1, ss)] {
        assert_eq!(crate::gpu::native_frame::images::refill::msaa_window(&cell(0, window), ss), Ok(()), "{window:?}");
    }
    for level in 1..4 {
        assert_eq!(crate::gpu::native_frame::images::refill::msaa_window(&cell(level, (0, ss)), ss), Err(name::IMAGE_MEMORY_WRITE_NOT_APPLIED), "level {level}");
    }
    for window in [(5, 5), (6, 5), (0, ss + 1), (ss, ss + 8)] {
        assert_eq!(crate::gpu::native_frame::images::refill::msaa_window(&cell(0, window), ss), Err(name::IMAGE_MEMORY_WRITE_NOT_APPLIED), "{window:?}");
    }
    // The fill of a window is one job a layer carrying the window as the words' interval (every sample in the kernel's invocation); a plane fill (the CPU route) is one job.
    let l = MsaaLayout::for_game(&desc(27, 3, 133, 71, 3), 4).unwrap();
    let view = vk::ImageView::null();
    let (planes, guest) = msaaimg::store_jobs(view, &l, &[Fill::guest(2, 0x1000, 64, 4096), Fill::planes(1, 0x9000)]).unwrap();
    assert_eq!((planes.len(), guest.len()), (1, 1));
    for j in &guest {
        assert_eq!((j.layer, j.sample, j.addr, j.words[9], j.words[10]), (2, 0, 0x1000, 64, 4096));
        assert_eq!(j.words, l.plane_words_all(2, 64, 4096).unwrap());
        let pc = j.push_constants();
        assert_eq!((pc[0], pc[1], pc[30], pc[31], &pc[2..30]), (0x1000, 0, 2, 0, &j.words[..]));
        assert_eq!(j.groups(), (133u32.div_ceil(8), 71u32.div_ceil(8)));
    }
    assert_eq!((planes[0].layer, planes[0].addr), (1, 0x9000));
    // A window past the layer has no words: the named refusal, nothing recorded.
    assert_eq!(msaaimg::store_jobs(view, &l, &[Fill::guest(0, 0, 0, l.slice_size + 1)]).unwrap_err(), name::IMAGE_GPU_WRITTEN_RANGE);
    let _ = GuestJob { view, addr: 0, words: [0; 28], layer: 0, sample: 0 };
}
