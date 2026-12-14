//! Occupied-byte proof for a single-level thick volume (`NativeLayout::for_game_3d`: one mip, no tail). The volume is one slice of
//! slabs of `block_d` texel slices, each slab a row-major grid of blocks, and each block a bijection between its padded texel
//! coordinates and its bytes. A byte is a texel's exactly when its block's texel lies inside the logical width, height and depth, so a
//! clip is proved by geometry for the blocks it covers whole and by the padded texels of the at most two blocks it cuts. The thick
//! forms of `detile_native` and `tile_native` (`NativeLayout::device_words`) already move this layout; this is the range proof they
//! lacked. Nothing here reads memory. Cost: 16 offset lookups for the bijection check, then at most two scans of one block's padded
//! texels (at most 65,536 lookups each).

use crate::gpu::native_frame::detile::NativeLayout;

const MAX_BLOCK_LOG2: u32 = 16;

/// The logical (width, height, depth) of a single-level thick colour volume whose blocks this module can prove, or None. The layout
/// must have no mip tail, no repack and no multisampling, grid sizes that are whole blocks, and in-block offsets of the unit
/// coordinates that are independent (a bijection from the block's texels onto its bytes).
pub(super) fn shape(layout: &NativeLayout) -> Option<(u32, u32, u32)> {
    let (t, m) = (layout.thick.as_ref()?, layout.mips.first()?);
    if layout.linear || layout.msaa.is_some() || layout.repack || layout.mips.len() != 1 || m.tail.is_some() || m.offset != 0
        || t.mip_depth.len() != 1 || t.mip_depth[0] != t.depth || m.texel_w != m.width || m.texel_h != m.height
        || m.width == 0 || m.height == 0 || t.depth == 0
    {
        return None;
    }
    let (bw, bh, bd) = (layout.block_w, layout.block_h, t.block_d);
    if !(bw.is_power_of_two() && bh.is_power_of_two() && bd.is_power_of_two())
        || layout.block_log2 > MAX_BLOCK_LOG2
        || layout.elem_log2 > 4
        || layout.block_log2 < layout.elem_log2
    {
        return None;
    }
    let elem = 1u64 << layout.elem_log2;
    let bytes = 1u64 << layout.block_log2;
    if u64::from(bw) * u64::from(bh) * u64::from(bd) * elem != bytes {
        return None;
    }
    if m.pitch % bw != 0 || m.padded_height % bh != 0 || t.padded_depth % bd != 0
        || m.pitch < m.width || m.padded_height < m.height || t.padded_depth < t.depth
    {
        return None;
    }
    let chain = u64::from(m.pitch) * u64::from(m.padded_height) * elem;
    if t.chain_slice != chain || chain.checked_mul(u64::from(t.padded_depth))? != layout.slice_size {
        return None;
    }
    full_rank(layout, bytes, elem)?;
    Some((m.texel_w, m.texel_h, t.depth))
}

/// The in-block offset is XOR-linear in the coordinates, so the unit coordinates' offsets (as element slots) must be independent over
/// GF(2) and as many as the block's slot bits: then every slot of every block is exactly one texel's.
fn full_rank(layout: &NativeLayout, bytes: u64, elem: u64) -> Option<()> {
    let t = layout.thick.as_ref()?;
    let mut basis = [0u64; 64];
    let mut count = 0;
    let axes = [layout.block_w.trailing_zeros(), layout.block_h.trailing_zeros(), t.block_d.trailing_zeros()];
    for (axis, bits) in axes.into_iter().enumerate() {
        for i in 0..bits {
            let at = 1u32 << i;
            let offset = match axis {
                0 => layout.offset_3d(at, 0, 0),
                1 => layout.offset_3d(0, at, 0),
                _ => layout.offset_3d(0, 0, at),
            };
            if offset >= bytes || offset & (elem - 1) != 0 {
                return None;
            }
            let mut v = offset >> layout.elem_log2;
            while v != 0 {
                let top = 63 - v.leading_zeros() as usize;
                if basis[top] == 0 {
                    basis[top] = v;
                    count += 1;
                    break;
                }
                v ^= basis[top];
            }
            if v == 0 {
                return None;
            }
        }
    }
    (count == layout.block_log2 - layout.elem_log2).then_some(())
}

/// Every byte of `[lo, hi)` of the volume's slice is a texel's. A whole block is proved by its position (its grid cell lies inside the
/// logical extent), a cut block by every padded texel of that block missing the clip.
pub(super) fn occupied_clip(layout: &NativeLayout, lo: u64, hi: u64) -> Option<()> {
    let (w, h, d) = shape(layout)?;
    let t = layout.thick.as_ref()?;
    let m = &layout.mips[0];
    let (bw, bh, bd) = (layout.block_w, layout.block_h, t.block_d);
    let bytes = 1u64 << layout.block_log2;
    let elem = 1u64 << layout.elem_log2;
    if lo >= hi || hi > layout.slice_size {
        return None;
    }
    let (cols, rows) = (u64::from(m.pitch / bw), u64::from(m.padded_height / bh));
    let per_slab = cols * rows;
    if per_slab == 0 {
        return None;
    }
    let first_full = lo.div_ceil(bytes);
    let full_end = hi / bytes;
    if first_full < full_end {
        // The blocks wholly inside the extent are the columns, rows and slabs below (c, r, s). A linear range of blocks lies in that
        // box only if it stays in one row, or covers whole rows of a slab, or covers whole slabs.
        let (c, r, s) = (u64::from(w / bw), u64::from(h / bh), u64::from(d / bd));
        let last = full_end - 1;
        let (last_slab, last_row, last_col) = (last / per_slab, last % per_slab / cols, last % cols);
        let spans_slabs = first_full / per_slab != last_slab;
        let spans_rows = first_full / cols != last / cols;
        let inside = last_slab < s
            && if spans_slabs {
                r == rows && c == cols
            } else if spans_rows {
                c == cols && last_row < r
            } else {
                last_row < r && last_col < c
            };
        if !inside {
            return None;
        }
    }
    let edge = |a: u64, b: u64| -> Option<()> {
        let n = a / bytes;
        let (s, r, c) = (n / per_slab, n % per_slab / cols, n % cols);
        let x0 = u32::try_from(c * u64::from(bw)).ok()?;
        let y0 = u32::try_from(r * u64::from(bh)).ok()?;
        let z0 = u32::try_from(s * u64::from(bd)).ok()?;
        let (x1, y1, z1) = (x0.checked_add(bw)?, y0.checked_add(bh)?, z0.checked_add(bd)?);
        if x1 > m.pitch || y1 > m.padded_height || z1 > t.padded_depth {
            return None;
        }
        let (iw, ih, id) = (w.min(x1).max(x0) - x0, h.min(y1).max(y0) - y0, d.min(z1).max(z0) - z0);
        if (iw, ih, id) == (bw, bh, bd) {
            return Some(());
        }
        if u64::from(iw) * u64::from(ih) * u64::from(id) * elem < b - a {
            return None;
        }
        for z in z0..z1 {
            for y in y0..y1 {
                // Inside the extent only the columns from the logical width on are padding.
                let from = if y < h && z < d { w.max(x0) } else { x0 };
                for x in from..x1 {
                    let at = layout.offset_3d(x, y, z);
                    if at < b && at + elem > a {
                        return None;
                    }
                }
            }
        }
        Some(())
    };
    if lo % bytes != 0 {
        let end = hi.min(first_full * bytes);
        edge(lo, end)?;
        if end == hi {
            return Some(());
        }
    }
    if hi % bytes != 0 {
        edge(full_end * bytes, hi)?;
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::detile::SurfaceDesc;

    fn vol(sw_mode: u32, format: u16, width: u32, height: u32, slices: u32) -> NativeLayout {
        NativeLayout::for_game_3d(&SurfaceDesc { sw_mode, format, width, height, levels: 1, slices, linear_pitch: None }).unwrap()
    }

    // Formats 64, 77 and 56 are 8, 16 and 4 byte elements. The 4-byte block is 32x32x16, so 64x32x20 holds two whole blocks and two
    // cut ones, 40x40x16 one whole and three cut, and 64x64x32 eight whole.
    fn cases() -> Vec<(&'static str, NativeLayout)> {
        vec![
            ("27x15x9 8B", vol(9, 64, 27, 15, 9)),
            ("27x15x9 16B", vol(9, 77, 27, 15, 9)),
            ("64x32x20 4B", vol(9, 56, 64, 32, 20)),
            ("40x40x16 4B", vol(9, 56, 40, 40, 16)),
            ("64x64x32 4B", vol(9, 56, 64, 64, 32)),
        ]
    }

    /// Untaken bytes before each byte, from every texel's own offset: the independent oracle.
    fn unoccupied_prefix(l: &NativeLayout) -> Vec<u32> {
        let (w, h, d) = shape(l).unwrap();
        let elem = 1usize << l.elem_log2;
        let mut taken = vec![false; l.slice_size as usize];
        for z in 0..d {
            for y in 0..h {
                for x in 0..w {
                    let at = l.offset_3d(x, y, z) as usize;
                    for k in 0..elem {
                        assert!(!taken[at + k], "two texels share byte {}", at + k);
                        taken[at + k] = true;
                    }
                }
            }
        }
        let mut prefix = vec![0u32];
        for &t in &taken {
            prefix.push(prefix[prefix.len() - 1] + u32::from(!t));
        }
        prefix
    }

    fn candidates(l: &NativeLayout, un: &[u32]) -> Vec<u64> {
        let bytes = 1u64 << l.block_log2;
        let end = l.slice_size;
        let mut v = Vec::new();
        for k in 0..=end / bytes {
            for d in [0, 1, 8] {
                v.extend([k * bytes + d, (k * bytes).saturating_sub(d)]);
            }
        }
        for k in 0..end / bytes {
            let flips: Vec<u64> = (k * bytes + 1..(k + 1) * bytes)
                .filter(|&i| un[i as usize] - un[i as usize - 1] != un[i as usize + 1] - un[i as usize])
                .collect();
            for &i in flips.iter().step_by((flips.len() / 4).max(1)).take(4) {
                v.extend([i - 1, i, i + 1]);
            }
        }
        v.retain(|&x| x <= end);
        v.sort_unstable();
        v.dedup();
        v
    }

    #[test]
    fn volume_blocks_are_a_bijection_onto_their_bytes() {
        for (name, l) in cases() {
            let (t, m) = (l.thick.as_ref().unwrap(), &l.mips[0]);
            let elem = 1u64 << l.elem_log2;
            let mut seen = vec![false; (l.slice_size / elem) as usize];
            for z in 0..t.padded_depth {
                for y in 0..m.padded_height {
                    for x in 0..m.pitch {
                        let at = l.offset_3d(x, y, z);
                        assert_eq!(at % elem, 0, "{name} {x},{y},{z}");
                        let slot = (at / elem) as usize;
                        assert!(!seen[slot], "{name} {x},{y},{z} repeats a slot");
                        seen[slot] = true;
                    }
                }
            }
            assert!(seen.iter().all(|s| *s), "{name}: a byte belongs to no texel");
        }
    }

    #[test]
    fn volume_clip_matches_the_texel_byte_oracle() {
        let (mut yes, mut no, mut whole_blocks) = (0, 0, 0);
        for (name, l) in cases() {
            let bytes = 1u64 << l.block_log2;
            let un = unoccupied_prefix(&l);
            let c = candidates(&l, &un);
            for (i, &lo) in c.iter().enumerate() {
                for &hi in &c[i + 1..] {
                    let want = un[hi as usize] == un[lo as usize];
                    assert_eq!(occupied_clip(&l, lo, hi).is_some(), want, "{name} [{lo:#x}, {hi:#x})");
                    if want {
                        yes += 1;
                        whole_blocks += usize::from(hi / bytes > lo.div_ceil(bytes));
                    } else {
                        no += 1;
                    }
                }
            }
        }
        assert!(yes > 50 && no > 50 && whole_blocks > 10, "yes {yes}, no {no}, whole {whole_blocks}");
    }

    #[test]
    fn volume_proof_refuses_thin_chained_and_out_of_range_layouts() {
        let thin = NativeLayout::for_game(&SurfaceDesc { sw_mode: 27, format: 64, width: 64, height: 64, levels: 1, slices: 1, linear_pitch: None }).unwrap();
        assert!(shape(&thin).is_none() && occupied_clip(&thin, 0, 8).is_none());
        let chain = NativeLayout::for_game_3d(&SurfaceDesc { sw_mode: 9, format: 56, width: 37, height: 21, levels: 3, slices: 13, linear_pitch: None }).unwrap();
        assert!(shape(&chain).is_none(), "a mip chain is not one level");
        let full = vol(9, 56, 64, 64, 32);
        assert!(occupied_clip(&full, 0, full.slice_size).is_some());
        assert!(occupied_clip(&full, 0, full.slice_size + 1).is_none());
        assert!(occupied_clip(&full, 5, 5).is_none() && occupied_clip(&full, 9, 8).is_none());
        let cut = vol(9, 64, 27, 15, 9);
        assert_eq!(shape(&cut), Some((27, 15, 9)));
        assert_eq!(cut.slice_size, 65536);
        assert!(occupied_clip(&cut, 0, cut.slice_size).is_none(), "the block's padding is not a texel");
    }

    #[test]
    fn volume_clip_words_carry_the_thick_form() {
        let l = vol(9, 56, 64, 32, 20);
        let (lo, hi) = (0, 2 * 65536);
        occupied_clip(&l, lo, hi).expect("two whole blocks are texels");
        let w = l.device_words(0, 0, lo, hi).expect("thick words");
        assert_eq!((w[1], w[2], w[3]), (64, 32, 20));
        assert_ne!(w[6] & rdna::kernels::DETILE_NATIVE_THICK, 0);
        assert_eq!((u64::from(w[9]), u64::from(w[10])), (lo, hi));
        assert_eq!(u64::from(w[7]) * 4, 64 * 32 * 20 * 4);
    }
}
