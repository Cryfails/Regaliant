//! Multisampled 2D surfaces: AMD addrlib's multi-fragment address (`Gfx10Lib::ComputeSurfaceAddrFromCoordMacroTiled`, `numFrags > 1`).
//!
//! Rules, each from AMD's address library (`gfx10addrlib.cpp`, `gfx10addrlib.h`, `addrlib2.cpp`):
//!
//! 1. Which modes: `ValidateSwModeParams` accepts a multisampled (`numFrags > 1`) surface only in a mode of `Gfx10MsaaSwModeMask` =
//!    `Gfx10ZSwModeMask | Gfx10RenderSwModeMask` (Z_X and R_X, and the two VAR modes the chip does not offer, see `on_chip_2d`): here the 64 KiB
//!    modes 24 and 27. Z-order modes take `bpp <= 64` and, with `numFrags > 1`, `bpp <= 32` and no colour flag (`IsZOrderSwizzle`
//!    branch), so mode 24 refuses an element wider than 4 bytes; a Z-order mode also refuses a block-compressed format, and the other
//!    modes (S, D, 256 B) refuse `msaa` outright. `GetBlockSize(swizzle) >= m_pipeInterleaveBytes * numFrags` holds for 64 KiB up to 8
//!    fragments (`numFrags > 8` is `ValidateNonSwModeParams`'s refusal). `ValidateNonSwModeParams` rejects `msaa && mipmap` for a 2D resource:
//!    one level. Array slices are allowed.
//! 2. The block: `Lib::ComputeThinBlockDimension`: `log2NumEle = log2BlkSize - log2EleBytes - log2Samples`; `widthPrecedent =
//!    ((log2Samples & 1) == 0) || ((log2BlkSize & 1) != 0)`; `log2Width = (log2NumEle + widthPrecedent) / 2`, height the rest.
//! 3. The size: `ComputeSurfaceInfoMacroTiled` aligns pitch to the block width and height to the block height and, for a single level,
//!    `sliceSize = pitch * height * (bpp >> 3) * numFrags`; `surfSize = sliceSize * numSlices`.
//! 4. The address (`numFrags > 1` branch): `sliceSize * slice + (blkIdx << blkSizeLog2) + (blkOffset ^ pipeBankXor)` with `blkIdx = yb *
//!    (pitch / blockWidth) + xb` and `blkOffset = ComputeOffsetFromSwizzlePattern(pattern, blkSizeLog2, x, y, slice, sample)`: address bit i
//!    of the offset is the parity of `x & mask_x[i]`, `y & mask_y[i]`, `slice & mask_z[i]` and `sample & mask_s[i]` (the four 16-bit fields
//!    of the pattern bit), the full coordinates. `GetSwizzlePatternInfo` takes the `64K_Z_X` / `64K_R_X` table of the fragment count
//!    (`1xaa`, `2xaa`, `4xaa`, `8xaa`) at the row `colorBaseIndex + elemLog2`, the same pipe input as every XOR mode (`GAME_PIPES`). The
//!    slice and the sample terms are therefore modelled together (it was `detile_slice_xor_unmodeled`). No pipe-bank XOR from the T# (as
//!    everywhere in this module).
//!
//! The data a multisampled surface detiles to is one plane per sample, sample-major: `dst[((s * height + y) * width + x) * elem_bytes]`.
//! Cost: per-axis tables over the padded extent built once per surface (O(pitch + height) integer parities); an address is three table
//! reads and an XOR. Nothing runs per frame unless the surface is read.

use super::*;

/// The layout of a multisampled 2D surface in mode 24 or 27 (`MsaaLayout::for_game`).
#[derive(Clone, Debug)]
pub struct MsaaLayout {
    pub sw: u32,
    pub elem_log2: u32,
    /// Fragments (samples) per pixel: 2, 4 or 8.
    pub frags: u32,
    pub block_w: u32,
    pub block_h: u32,
    /// The surface in pixels.
    pub width: u32,
    pub height: u32,
    /// Row pitch and padded height in pixels.
    pub pitch: u32,
    pub padded_height: u32,
    /// Bytes per array slice: `pitch * padded_height * element bytes * frags`.
    pub slice_size: u64,
    xs: Vec<u32>,
    ys: Vec<u32>,
    /// The offset of each sample index (the pattern's fourth field).
    ss: Vec<u32>,
    z_masks: [u16; 16],
    /// The element is a 10_10_10_2 texel (`images::vkformat::is_repacked`; always a 4-byte element): the plane detile writes each 32-bit element rotated right
    /// by two bits (`vkformat::repack_texel`) and the tile takes it back (`unpack_texel`), as the single-sample detile and tile do (`NativeLayout::repack`);
    /// the kernels' words carry the rotate bit (`DETILE_NATIVE_ROTATE`, the device twin of the same rotation). fixm6alias5m: addrlib's address does not
    /// depend on the element's bit order, so the rotation is the only difference to a plain 4-byte element.
    pub repack: bool,
}

/// log2 of the block width and height in pixels of a 64 KiB multisampled surface (rule 2).
pub fn msaa_block_log2(elem_log2: u32, frags_log2: u32) -> (u32, u32) {
    let blk = 16u32;
    let n = blk - elem_log2 - frags_log2;
    let width_precedent = u32::from((frags_log2 & 1) == 0 || (blk & 1) != 0);
    let lw = (n + width_precedent) / 2;
    (lw, n - lw)
}

impl MsaaLayout {
    /// The layout of `desc` with `frags` fragments per pixel under the chip's pipe input, or the refusal by name. `desc.slices` is the
    /// number of array slices. Refusals: `swizzle_mode_not_on_chip` for a mode with no table; `detile_msaa_unmodeled` for a fragment
    /// count other than 2, 4 or 8, more than one level, a block format, an empty extent, a mode other than 24 and 27, or mode 24 with an
    /// element wider than 4 bytes (rule 1); `detile_format_unmapped` for an unknown format.
    pub fn for_game(desc: &SurfaceDesc, frags: u32) -> Result<MsaaLayout, Refusal> {
        let (elem_log2, block) = format_elem(desc.format)?;
        if !on_chip_2d(desc.sw_mode) {
            return Err(Refusal::SwizzleModeNotOnChip);
        }
        let frags_log2 = match frags {
            2 => 1,
            4 => 2,
            8 => 3,
            _ => return Err(Refusal::MsaaUnmodeled),
        };
        if !matches!(desc.sw_mode, 24 | 27) || desc.levels > 1 || block || desc.width == 0 || desc.height == 0 || (desc.sw_mode == 24 && elem_log2 > 2) {
            return Err(Refusal::MsaaUnmodeled);
        }
        let repack = crate::gpu::native_frame::images::vkformat::is_repacked(desc.format);
        // Every repacked format has a 4-byte element (`vkformat::is_repacked`: 10_10_10_2); the rotate bit has no meaning for another size.
        if repack && elem_log2 != 2 {
            return Err(Refusal::MsaaUnmodeled);
        }
        let p = pattern_aa(desc.sw_mode, elem_log2, game_pipes(desc.sw_mode, elem_log2), frags_log2)?;
        let (lw, lh) = msaa_block_log2(elem_log2, frags_log2);
        let (bw, bh) = (1u32 << lw, 1u32 << lh);
        let (pitch, ph) = (desc.width.next_multiple_of(bw), desc.height.next_multiple_of(bh));
        let slice_size = (pitch as u64 * ph as u64 * frags as u64) << elem_log2;
        let mut z_masks = [0u16; 16];
        for (m, &bit) in z_masks.iter_mut().zip(&p[..16]) {
            *m = (bit >> 32) as u16;
        }
        Ok(MsaaLayout {
            sw: desc.sw_mode,
            elem_log2,
            frags,
            block_w: bw,
            block_h: bh,
            width: desc.width,
            height: desc.height,
            pitch,
            padded_height: ph,
            slice_size,
            xs: (0..pitch).map(|x| field_offset(&p, 16, 0, x)).collect(),
            ys: (0..ph).map(|y| field_offset(&p, 16, 1, y)).collect(),
            ss: (0..frags).map(|s| field_offset(&p, 16, 3, s)).collect(),
            z_masks,
            repack,
        })
    }

    /// Total bytes of `slices` array slices.
    pub fn size(&self, slices: u32) -> u64 {
        self.slice_size * u64::from(slices.max(1))
    }

    /// The in-block bits array slice `z` XORs in (the parity of `z & mask_z[i]` for address bit i).
    fn slice_xor(&self, z: u32) -> u32 {
        self.z_masks.iter().enumerate().fold(0, |o, (bit, &m)| o | (((z & u32::from(m)).count_ones() & 1) << bit))
    }

    /// Byte offset of fragment `sample` of pixel (x, y) in array slice `slice` (rule 4). `x < pitch`, `y < padded_height`, `sample < frags`.
    pub fn offset(&self, slice: u32, x: u32, y: u32, sample: u32) -> u64 {
        let pitch_blocks = u64::from(self.pitch / self.block_w);
        let blk = (u64::from(y / self.block_h) * pitch_blocks + u64::from(x / self.block_w)) << 16;
        slice as u64 * self.slice_size + blk + u64::from(self.xs[x as usize] ^ self.ys[y as usize] ^ self.ss[sample as usize] ^ self.slice_xor(slice))
    }

    /// The shifts word's rotate bit for the kernels (`rdna::kernels::DETILE_NATIVE_ROTATE`) of a repacked 10_10_10_2 element, else 0.
    fn rotate_bit(&self) -> u32 {
        if self.repack { rdna::kernels::DETILE_NATIVE_ROTATE } else { 0 }
    }

    /// The words (`NativeLayout::device_words`' layout of the 2D form) `rdna::kernels::detile_native` and `tile_native` take to move fragment
    /// plane `sample` of one array slice between its tiled bytes (`src`/`dst` at the slice's first byte; the interval `[lo, hi)` of them) and
    /// the plane's tightly packed rows. The address of a fragment is XOR-linear in x, y, the sample index and the slice index (rule 4), so the
    /// sample and slice terms are the kernel's one constant "slice word" `ss[sample] ^ slice_xor(slice)`, and the plane is a surface of its own
    /// in the kernel's arithmetic: one dispatch per (sample, slice), no kernel change. None: a slice of 4 GiB or more, an interval outside it,
    /// a sample index past the fragment count, or a table the kernel's masks do not hold (longer than 2^16).
    pub fn plane_words(&self, sample: u32, slice: u32, lo: u64, hi: u64) -> Option<[u32; 28]> {
        if self.slice_size >= 1 << 32 || hi > self.slice_size || lo > hi || sample >= self.frags {
            return None;
        }
        let (mx, my) = (axis_masks(&self.xs)?, axis_masks(&self.ys)?);
        let mut w = [0u32; 28];
        for i in 0..16 {
            w[12 + i] = mx[i] | my[i] << 16;
        }
        w[1] = self.width;
        w[2] = self.height;
        w[5] = self.pitch / self.block_w;
        w[6] = 16 | self.block_w.trailing_zeros() << 8 | self.block_h.trailing_zeros() << 16 | self.elem_log2 << 24 | self.rotate_bit();
        w[7] = (u64::from(self.width) * u64::from(self.height) << self.elem_log2).div_ceil(4) as u32;
        w[8] = self.ss[sample as usize] ^ self.slice_xor(slice);
        w[9] = lo as u32;
        w[10] = hi as u32;
        Some(w)
    }

    /// The words of the fused kernels that move every sample of an element in one invocation (`rdna::kernels::msaa_guest_store`, `msaa_guest_load`): the words
    /// of [`MsaaLayout::plane_words`] for sample 0 (the slice word is the slice's alone), with words 0, 3 and 4 the address bits the sample index bits 0, 1 and 2
    /// XOR in and word 7 the fragment count. The address of a fragment is XOR-linear in the sample index (rule 4, `ss`), which is checked here for every
    /// sample, and the sample bits lie inside the 64 KiB block (`ss[s] < 1 << 16`), so the sample's offset is the sample 0 offset XOR its bits. None where
    /// `plane_words` is None, or where the table is not XOR-linear.
    pub fn plane_words_all(&self, slice: u32, lo: u64, hi: u64) -> Option<[u32; 28]> {
        let mut w = self.plane_words(0, slice, lo, hi)?;
        let zx = self.slice_xor(slice);
        // Sample 0 contributes nothing of its own (the slice word is the slice's alone).
        if self.ss[0] != 0 || self.frags > 8 {
            return None;
        }
        w[8] = zx;
        let col = |j: usize| self.ss.get(1 << j).copied().unwrap_or(0);
        let cols = [col(0), col(1), col(2)];
        for (s, &bits) in self.ss.iter().enumerate() {
            let want = (0..3).filter(|j| s >> j & 1 == 1).fold(0, |a, j| a ^ cols[j]);
            if bits != want || bits >= 1 << 16 {
                return None;
            }
        }
        (w[0], w[3], w[4], w[7]) = (cols[0], cols[1], cols[2], self.frags);
        Some(w)
    }

    /// Calls `f(sample, x, y, byte_offset)` for every fragment of array slice `slice` (sample-major, then row order) until it returns false.
    fn walk(&self, slice: u32, mut f: impl FnMut(usize, usize, usize, usize) -> bool) {
        let zx = self.slice_xor(slice);
        let base = slice as u64 * self.slice_size;
        let pitch_blocks = u64::from(self.pitch / self.block_w);
        let (lw, lh) = (self.block_w.trailing_zeros(), self.block_h.trailing_zeros());
        for s in 0..self.frags as usize {
            let so = self.ss[s] ^ zx;
            for y in 0..self.height as usize {
                let row = base + ((y as u64 >> lh) * pitch_blocks << 16);
                let yo = self.ys[y] ^ so;
                for x in 0..self.width as usize {
                    let o = row + (((x >> lw) as u64) << 16) + u64::from(self.xs[x] ^ yo);
                    if !f(s, x, y, o as usize) {
                        return;
                    }
                }
            }
        }
    }

    /// Array slice `slice` from its tiled bytes `src` (the slice's chain starts at `src[0]`) as one plane per sample (`dst` is
    /// `frags * width * height * element bytes`). Elements beyond `src` are zeros.
    pub fn detile_slice_into(&self, src: &[u8], slice: u32, dst: &mut [u8]) {
        let e = 1usize << self.elem_log2;
        let (w, h) = (self.width as usize, self.height as usize);
        assert_eq!(dst.len(), self.frags as usize * w * h * e, "detile_slice_into: destination size");
        // The slice index still takes part in the address (the pattern's slice bits); its bytes start at `src[0]`.
        let zx = self.slice_xor(slice);
        let pitch_blocks = u64::from(self.pitch / self.block_w);
        let (lw, lh) = (self.block_w.trailing_zeros(), self.block_h.trailing_zeros());
        for s in 0..self.frags as usize {
            let so = self.ss[s] ^ zx;
            for y in 0..h {
                let row = (y as u64 >> lh) * pitch_blocks << 16;
                let yo = self.ys[y] ^ so;
                for x in 0..w {
                    let o = (row + (((x >> lw) as u64) << 16) + u64::from(self.xs[x] ^ yo)) as usize;
                    let d = ((s * h + y) * w + x) * e;
                    match src.get(o..o + e) {
                        Some(b) => dst[d..d + e].copy_from_slice(b),
                        None => dst[d..d + e].fill(0),
                    }
                }
            }
        }
        if self.repack {
            repack_elements(dst, false);
        }
    }

    /// The inverse of [`MsaaLayout::detile_slice_into`] for array slice `slice` of a whole-surface buffer: `planes` into `tiled`. Err
    /// `detile_buffer_short` when a fragment would land beyond `tiled`.
    pub fn tile_slice(&self, planes: &[u8], slice: u32, tiled: &mut [u8]) -> Result<(), Refusal> {
        let e = 1usize << self.elem_log2;
        let (w, h) = (self.width as usize, self.height as usize);
        assert_eq!(planes.len(), self.frags as usize * w * h * e, "tile_slice: source size");
        // A repacked 10_10_10_2 element goes back to the guest's own bits (as `NativeLayout::tile_mip` does).
        let unpacked;
        let planes = if self.repack {
            let mut v = planes.to_vec();
            repack_elements(&mut v, true);
            unpacked = v;
            &unpacked[..]
        } else {
            planes
        };
        let mut ok = true;
        self.walk(slice, |s, x, y, o| {
            let at = ((s * h + y) * w + x) * e;
            match tiled.get_mut(o..o + e) {
                Some(d) => d.copy_from_slice(&planes[at..at + e]),
                None => ok = false,
            }
            ok
        });
        if ok {
            Ok(())
        } else {
            Err(Refusal::BufferShort)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FMT: [u16; 5] = [1, 14, 56, 64, 77];

    fn desc(sw: u32, el: usize, w: u32, h: u32, slices: u32) -> SurfaceDesc {
        SurfaceDesc { sw_mode: sw, format: FMT[el], width: w, height: h, levels: 1, slices, linear_pitch: None }
    }

    /// addrlib's `ComputeOffsetFromSwizzlePattern`, bit by bit.
    fn oracle(p: &[u64; 20], x: u32, y: u32, z: u32, s: u32) -> u32 {
        let par = |v: u32, m: u64, f: u32| (v & ((m >> (16 * f)) & 0xFFFF) as u32).count_ones() & 1;
        (0..16).fold(0, |o, i| o | ((par(x, p[i], 0) ^ par(y, p[i], 1) ^ par(z, p[i], 2) ^ par(s, p[i], 3)) << i))
    }

    fn noise(n: usize, seed: usize) -> Vec<u8> {
        (0..n).map(|i| (i.wrapping_mul(2654435761).wrapping_add(seed * 7919) >> 5) as u8).collect()
    }

    /// Rule 2 (`ComputeThinBlockDimension`): the block of every (element size, fragment count) holds exactly 2^16 bytes, and the transcribed
    /// pattern of every pipe group reaches exactly those coordinate bits (one block maps onto its element slots once each).
    #[test]
    fn the_block_of_every_mode_element_size_and_fragment_count_is_a_bijection_of_the_pattern() {
        for sw in [24u32, 27] {
            for el in 0..5usize {
                if sw == 24 && el > 2 {
                    assert_eq!(MsaaLayout::for_game(&desc(sw, el, 64, 64, 1), 4).unwrap_err(), Refusal::MsaaUnmodeled, "mode 24 elem {el}");
                    continue;
                }
                for frags in [2u32, 4, 8] {
                    let why = format!("mode {sw} elem {el} frags {frags}");
                    let fl = frags.trailing_zeros();
                    let (lw, lh) = msaa_block_log2(el as u32, fl);
                    assert_eq!(lw + lh + el as u32 + fl, 16, "{why}");
                    let l = MsaaLayout::for_game(&desc(sw, el, 150, 90, 1), frags).unwrap_or_else(|e| panic!("{why}: {e}"));
                    assert_eq!((l.block_w, l.block_h), (1 << lw, 1 << lh), "{why}");
                    let p = pattern_aa(sw, el as u32, GAME_PIPES, fl).unwrap();
                    let mut seen = vec![false; 1 << (16 - el)];
                    for s in 0..frags {
                        for y in 0..l.block_h {
                            for x in 0..l.block_w {
                                let o = l.offset(0, x, y, s);
                                assert_eq!(o as u32, oracle(&p, x, y, 0, s), "{why}");
                                assert_eq!(o & ((1 << el) - 1), 0, "{why}");
                                assert!(!std::mem::replace(&mut seen[(o >> el) as usize], true), "{why}: ({x},{y},{s}) collides");
                            }
                        }
                    }
                    assert!(seen.iter().all(|&b| b), "{why}");
                }
            }
        }
    }

    /// Rules 3 and 4: the surface size, and the address of a fragment equals the equation over the full coordinates (above-block bits,
    /// the slice and the sample together) for coordinates over several blocks, array slices included.
    #[test]
    fn a_fragment_address_is_the_addrlib_equation_over_block_slice_and_sample() {
        let mut joint = 0;
        for sw in [24u32, 27] {
            for el in 0..=(if sw == 24 { 2 } else { 4 }) {
                for frags in [2u32, 4, 8] {
                    let why = format!("mode {sw} elem {el} frags {frags}");
                    let fl = frags.trailing_zeros();
                    let l = MsaaLayout::for_game(&desc(sw, el, 700, 330, 6), frags).unwrap();
                    assert_eq!(l.pitch % l.block_w, 0, "{why}");
                    assert_eq!(l.slice_size, (u64::from(l.pitch) * u64::from(l.padded_height) * u64::from(frags)) << el, "{why}");
                    assert_eq!(l.size(6), 6 * l.slice_size, "{why}");
                    let p = pattern_aa(sw, el as u32, GAME_PIPES, fl).unwrap();
                    let pitch_blocks = u64::from(l.pitch / l.block_w);
                    for z in 0..6u32 {
                        for s in 0..frags {
                            for y in (0..l.padded_height).step_by(37) {
                                for x in (0..l.pitch).step_by(53) {
                                    let blk = (u64::from(y / l.block_h) * pitch_blocks + u64::from(x / l.block_w)) << 16;
                                    let want = u64::from(z) * l.slice_size + blk + u64::from(oracle(&p, x, y, z, s));
                                    assert_eq!(l.offset(z, x, y, s), want, "{why} ({x},{y}) slice {z} sample {s}");
                                }
                            }
                        }
                    }
                    // The slice and the sample terms act together: a (slice, sample) pair differs from the pair of single changes.
                    if p[..16].iter().any(|b| (b >> 32) & 1 != 0) {
                        joint += 1;
                        assert_ne!(l.offset(1, 0, 0, 0) - l.slice_size, l.offset(0, 0, 0, 0), "{why}: the slice XOR");
                    }
                    assert_ne!(l.offset(0, 0, 0, 1), l.offset(0, 0, 0, 0), "{why}: the sample term");
                }
            }
        }
        assert!(joint > 0, "some pattern carries slice bits next to sample bits");
    }

    /// Detile and tile are inverse for one plane per sample, over a ragged extent and several array slices.
    #[test]
    fn detile_and_tile_round_trip_one_plane_per_sample() {
        for (sw, el, frags) in [(27u32, 2usize, 4u32), (27, 0, 2), (27, 4, 8), (24, 2, 8), (24, 1, 2), (27, 3, 4)] {
            let why = format!("mode {sw} elem {el} frags {frags}");
            let l = MsaaLayout::for_game(&desc(sw, el, 133, 71, 3), frags).unwrap();
            let e = 1usize << el;
            let planes: Vec<Vec<u8>> = (0..3).map(|z| noise(frags as usize * 133 * 71 * e, z + el)).collect();
            let mut tiled = vec![0u8; l.size(3) as usize];
            for z in 0..3u32 {
                l.tile_slice(&planes[z as usize], z, &mut tiled).unwrap();
            }
            for z in 0..3u32 {
                let mut out = vec![0u8; planes[z as usize].len()];
                l.detile_slice_into(&tiled[(z as u64 * l.slice_size) as usize..], z, &mut out);
                assert_eq!(out, planes[z as usize], "{why} slice {z}");
            }
            // Every written element lies inside its slice; a buffer that is too short is refused by name.
            let mut short = vec![0u8; l.slice_size as usize / 2];
            assert_eq!(l.tile_slice(&planes[0], 0, &mut short).unwrap_err().name(), "detile_buffer_short", "{why}");
        }
    }

    /// The kernel words of a fragment plane (`plane_words`) give, through the kernel's arithmetic written out here, the address of `offset` for
    /// every element of every sample plane of every slice; a refusal by name where the kernel cannot take the layout.
    #[test]
    fn the_plane_words_are_the_kernels_form_of_the_fragment_address() {
        for (sw, el, frags) in [(27u32, 2usize, 4u32), (27, 0, 2), (27, 4, 8), (24, 2, 8), (24, 1, 2), (27, 3, 4)] {
            let why = format!("mode {sw} elem {el} frags {frags}");
            let l = MsaaLayout::for_game(&desc(sw, el, 133, 71, 3), frags).unwrap();
            for z in 0..3u32 {
                for s in 0..frags {
                    let w = l.plane_words(s, z, 0, l.slice_size).unwrap_or_else(|| panic!("{why}"));
                    let (src_off, sw_, sh, pitch, shifts, zx) = (w[0], w[1], w[2], w[5], w[6], w[8]);
                    assert_eq!((src_off, sw_, sh), (0, 133, 71), "{why}");
                    let (bl, lw, lh) = (shifts & 0xFF, (shifts >> 8) & 0xFF, (shifts >> 16) & 0xFF);
                    assert_eq!((bl, (shifts >> 24) & 0xFF), (16, el as u32), "{why}");
                    for el_i in (0..sw_ * sh).step_by(7) {
                        let (x, y) = (el_i % sw_, el_i / sw_ % sh);
                        let blk = (((y >> lh) * pitch + (x >> lw)) as u64) << bl;
                        let inner = (0..16).fold(0u32, |o, i| o | ((((w[12 + i] & 0xFFFF) & x).count_ones() + ((w[12 + i] >> 16) & y).count_ones()) & 1) << i);
                        assert_eq!(u64::from(src_off) + blk + u64::from(inner ^ zx), l.offset(z, x, y, s) - u64::from(z) * l.slice_size, "{why} ({x},{y}) slice {z} sample {s}");
                    }
                }
            }
            assert_eq!(l.plane_words(frags, 0, 0, l.slice_size), None, "{why}: a sample past the count");
            assert_eq!(l.plane_words(0, 0, 1, 0), None, "{why}: lo past hi");
            assert_eq!(l.plane_words(0, 0, 0, l.slice_size + 1), None, "{why}: hi past the slice");
        }
    }

    /// `NativeLayout::for_game_msaa` is the layout's extent with its refusals; the single-sample readers refuse it by name (no kernel words).
    #[test]
    fn the_native_layout_of_a_multisampled_surface_carries_the_extent_and_no_single_sample_words() {
        let d = desc(27, 2, 133, 71, 3);
        let l = NativeLayout::for_game_msaa(&d, 4).unwrap();
        let m = MsaaLayout::for_game(&d, 4).unwrap();
        assert_eq!((l.slice_size, l.mips.len(), l.block_log2, l.thick.is_none()), (m.slice_size, 1, 16, true));
        assert_eq!((l.mips[0].width, l.mips[0].height, l.mips[0].pitch, l.mips[0].padded_height), (133, 71, m.pitch, m.padded_height));
        assert!(l.msaa.is_some() && l.device_words(0, 0, 0, l.slice_size).is_none() && l.level_bytes(0).is_none());
        assert!(NativeLayout::for_game(&d).unwrap().msaa.is_none());
        assert_eq!(NativeLayout::for_game_msaa(&d, 3).unwrap_err().name(), "detile_msaa_unmodeled");
    }

    /// Rule 1: every refusal by name, and the fragment count one is not this layout (it is `NativeLayout`).
    #[test]
    fn the_refusals_are_named() {
        let ok = desc(27, 2, 64, 64, 1);
        assert!(MsaaLayout::for_game(&ok, 4).is_ok());
        for frags in [0u32, 1, 3, 5, 6, 7, 9, 16] {
            assert_eq!(MsaaLayout::for_game(&ok, frags).unwrap_err().name(), "detile_msaa_unmodeled", "frags {frags}");
        }
        assert_eq!(MsaaLayout::for_game(&SurfaceDesc { levels: 2, ..ok }, 4).unwrap_err().name(), "detile_msaa_unmodeled");
        assert_eq!(MsaaLayout::for_game(&SurfaceDesc { format: 169, ..ok }, 4).unwrap_err().name(), "detile_msaa_unmodeled");
        assert_eq!(MsaaLayout::for_game(&SurfaceDesc { width: 0, ..ok }, 4).unwrap_err().name(), "detile_msaa_unmodeled");
        assert_eq!(MsaaLayout::for_game(&SurfaceDesc { format: 72, ..ok }, 4).unwrap_err().name(), "detile_format_unmapped");
        // The S, D and 256 B modes refuse `msaa` outright (`IsStandardSwizzle`, `IsDisplaySwizzle`, `IsBlock256b`), and linear.
        for sw in [0u32, 1, 2, 5, 6, 9, 10, 17, 18, 21, 22, 25, 26] {
            assert_eq!(MsaaLayout::for_game(&SurfaceDesc { sw_mode: sw, ..ok }, 4).unwrap_err().name(), "detile_msaa_unmodeled", "mode {sw}");
        }
        for sw in [3u32, 4, 7, 8, 11, 12, 15, 16, 19, 20, 23, 28, 29, 30, 31, 32] {
            assert_eq!(MsaaLayout::for_game(&SurfaceDesc { sw_mode: sw, ..ok }, 4).unwrap_err().name(), "swizzle_mode_not_on_chip", "mode {sw}");
        }
        // Mode 24 (Z-order) takes an element of up to 4 bytes with fragments; R_X takes every size.
        assert!(MsaaLayout::for_game(&SurfaceDesc { sw_mode: 24, ..ok }, 2).is_ok());
        assert_eq!(MsaaLayout::for_game(&SurfaceDesc { sw_mode: 24, format: 64, ..ok }, 2).unwrap_err().name(), "detile_msaa_unmodeled");
        assert!(MsaaLayout::for_game(&SurfaceDesc { format: 77, ..ok }, 8).is_ok());
    }

    /// fixm6alias5m, the rotate bit of a repacked 10_10_10_2 multisampled surface (addrlib `ComputeOffsetFromSwizzlePattern` gives the address, which does not depend on
    /// the element's bit order; `vkformat::repack_texel` is the rotation of the single-sample detile and tile, and `DETILE_NATIVE_ROTATE` its device twin). For every
    /// repacked format (six number kinds), mode 24 and 27, 2, 4 and 8 samples and array slices: the CPU detile gives each element rotated right by two and the CPU tile takes it
    /// back to the guest's bytes; the words of both kernels carry the rotate bit and nothing else differs from a plain 4-byte element's; and the kernels' arithmetic
    /// (address from the words, rotate by the bit) gives the same bytes as the CPU, both ways. Must change nothing: every other element size and a plain 4-byte format
    /// has no rotate bit and is detiled and tiled as before.
    #[test]
    fn a_repacked_multisample_surface_is_rotated_by_the_cpu_and_the_kernels_alike() {
        let rot = rdna::kernels::DETILE_NATIVE_ROTATE;
        let rotr = |b: &[u8]| -> Vec<u8> { b.chunks_exact(4).flat_map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]).rotate_right(2).to_le_bytes()).collect() };
        for sw in [24u32, 27] {
            for frags in [2u32, 4, 8] {
                for id in 44u16..=49 {
                    let d = SurfaceDesc { sw_mode: sw, format: id, width: 37, height: 23, levels: 1, slices: 3, linear_pitch: None };
                    let plain_d = SurfaceDesc { format: 56, ..d };
                    let (l, plain) = (MsaaLayout::for_game(&d, frags).unwrap(), MsaaLayout::for_game(&plain_d, frags).unwrap());
                    let why = format!("mode {sw} frags {frags} format {id}");
                    assert!(l.repack && !plain.repack, "{why}");
                    assert_eq!((l.elem_log2, l.slice_size, l.pitch, l.padded_height), (2, plain.slice_size, plain.pitch, plain.padded_height), "{why}: the same bytes of memory");
                    // The words: the rotate bit is the only difference.
                    for z in 0..3 {
                        for s in 0..frags {
                            let (a, b) = (l.plane_words(s, z, 0, l.slice_size).unwrap(), plain.plane_words(s, z, 0, l.slice_size).unwrap());
                            assert_eq!(a[6], b[6] | rot, "{why} sample {s}");
                            assert_eq!(a.iter().zip(&b).enumerate().filter(|(i, (x, y))| *i != 6 && x != y).count(), 0, "{why}");
                            assert_eq!(b[6] & rot, 0);
                        }
                        let (a, b) = (l.plane_words_all(z, 0, l.slice_size).unwrap(), plain.plane_words_all(z, 0, l.slice_size).unwrap());
                        assert_eq!(a[6], b[6] | rot, "{why} all-samples words");
                    }
                    let mut x = 0x9E37_79B9u32 ^ (id as u32) << 8 ^ frags;
                    let guest: Vec<u8> = (0..l.size(3) as usize).map(|_| { x ^= x << 13; x ^= x >> 17; x ^= x << 5; (x >> 7) as u8 }).collect();
                    let plane = (37 * 23 * 4) as usize;
                    for z in 0..3u32 {
                        let slice = &guest[z as usize * l.slice_size as usize..][..l.slice_size as usize];
                        let (mut cpu, mut plain_planes) = (vec![0u8; frags as usize * plane], vec![0u8; frags as usize * plane]);
                        l.detile_slice_into(slice, z, &mut cpu);
                        plain.detile_slice_into(slice, z, &mut plain_planes);
                        assert_eq!(cpu, rotr(&plain_planes), "{why} slice {z}: the CPU detile is the plain detile rotated right by two");
                        // The CPU tile is the inverse (`tile_slice` takes the whole surface's buffer: the slice's bytes start at `slice * slice_size`).
                        let mut back = vec![0u8; l.size(3) as usize];
                        l.tile_slice(&cpu, z, &mut back).unwrap();
                        let back_slice = &back[z as usize * l.slice_size as usize..][..l.slice_size as usize];
                        let mut again = vec![0u8; frags as usize * plane];
                        l.detile_slice_into(back_slice, z, &mut again);
                        assert_eq!(again, cpu, "{why} slice {z}: tile then detile");
                        let mut plain_back = vec![0u8; l.size(3) as usize];
                        plain.tile_slice(&plain_planes, z, &mut plain_back).unwrap();
                        assert_eq!(back, plain_back, "{why} slice {z}: the tiled guest bytes are the plain surface's");
                        // The kernels' arithmetic from the words: the address (`kernel_offset`, the sample's bits) and the rotation by the bit.
                        let all = l.plane_words_all(z, 0, l.slice_size).unwrap();
                        for s in 0..frags {
                            for y in 0..23u32 {
                                for xx in 0..37u32 {
                                    let off = kernel_offset(&all, xx, y) ^ (0..3).filter(|j| s >> j & 1 == 1).fold(0, |a, j| a ^ all[[0, 3, 4][j]]);
                                    let g = u32::from_le_bytes(slice[off as usize..off as usize + 4].try_into().unwrap());
                                    let store = if all[6] & rot != 0 { g.rotate_right(2) } else { g };
                                    let at = ((s as usize * 23 + y as usize) * 37 + xx as usize) * 4;
                                    assert_eq!(store.to_le_bytes(), cpu[at..at + 4], "{why} slice {z} sample {s} ({xx},{y}): the store kernel gives the CPU detile's bytes");
                                    let load = if all[6] & rot != 0 { store.rotate_left(2) } else { store };
                                    assert_eq!(load.to_le_bytes(), slice[off as usize..off as usize + 4], "{why}: the load kernel gives the guest's bytes");
                                }
                            }
                        }
                    }
                }
            }
        }
        // Must change nothing: no other element size has a rotate bit, and the extents are those of the unrepacked layouts.
        for el in 0..5usize {
            let l = MsaaLayout::for_game(&desc(27, el, 37, 23, 1), 4).unwrap();
            assert!(!l.repack && l.plane_words(0, 0, 0, l.slice_size).unwrap()[6] & rot == 0, "elem {el}");
        }
        let nl = NativeLayout::for_game_msaa(&SurfaceDesc { sw_mode: 27, format: 44, width: 37, height: 23, levels: 1, slices: 1, linear_pitch: None }, 4).unwrap();
        assert!(nl.repack && nl.msaa.as_ref().is_some_and(|m| m.repack) && nl.device_words(0, 0, 0, nl.slice_size).is_none());
        assert!(!NativeLayout::for_game_msaa(&desc(27, 2, 37, 23, 1), 4).unwrap().repack);
    }

    /// The address the kernels compute for the element (x, y) from `plane_words` (`images/tests/msaaguest4m.rs::kernel_offset`, restated: block, then the XOR of the
    /// parities, then the slice word).
    fn kernel_offset(w: &[u32; 28], x: u32, y: u32) -> u32 {
        let (pitch, shifts, zxor) = (w[5], w[6], w[8]);
        let (bl, lw, lh) = (shifts & 0xFF, (shifts >> 8) & 0xFF, (shifts >> 16) & 0xFF);
        let blk = (((y >> lh).wrapping_mul(pitch)).wrapping_add(x >> lw)) << bl;
        let xy = x | y << 16;
        let inner = (0..16).fold(0u32, |o, i| o | ((w[12 + i] & xy).count_ones() & 1) << i);
        blk.wrapping_add(inner ^ zxor)
    }
}
