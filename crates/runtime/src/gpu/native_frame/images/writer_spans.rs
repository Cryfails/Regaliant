//! Layout proofs for replay-only image writes. The renderer and scatter jobs
//! supply the subresources, render area and owned byte clips.

use std::ops::Range;

use ash::vk::{self, Handle};

use super::super::detile::NativeLayout;
use super::super::issue::allwhy::writer_log::{
    Extent, Home, ImageVersion, Origin, ReadVersion, RecordedWrites, Resource, Strength, WriterPrefix,
};
use super::{CoverRect, Entry, GuestRange, cover, format_table};

const LAYOUT_UNPROVED: &str = "writer_image_layout_unproved";
const MASK_LIMIT: &str = "writer_image_mask_limit";
const MAX_RUNS: usize = 2048;
const MAX_EDGE_ELEMENTS: u32 = 65_536;

/// Vulkan's selected view, effective colour write mask if this is a draw, and
/// the area reached by the operation. An absent area denotes the full view.
#[derive(Clone, Copy)]
pub(crate) struct ImageWrite {
    pub range: vk::ImageSubresourceRange,
    pub area: Option<CoverRect>,
    pub channels: Option<(vk::Format, u8)>,
    pub strength: Strength,
}

impl ImageWrite {
    pub(crate) fn new(aspect: vk::ImageAspectFlags, mip: u32, layers: (u32, u32), strength: Strength) -> Self {
        Self {
            range: vk::ImageSubresourceRange {
                aspect_mask: aspect,
                base_mip_level: mip,
                level_count: 1,
                base_array_layer: layers.0,
                layer_count: layers.1,
            },
            area: None,
            channels: None,
            strength,
        }
    }
}

/// A Vulkan image handle identifies an incarnation in this index because a
/// replay keeps replaced images alive in the store's graveyard. The index
/// belongs to that replay frame, and live eviction is excluded by policy.
pub(super) fn resource(image: vk::Image, aspect: vk::ImageAspectFlags, mip: u32, layer: u32, home: Home) -> Resource {
    Resource::Image(ImageVersion { incarnation: image.as_raw(), aspect: aspect.as_raw(), mip, layer, home })
}

pub(super) fn buffer_origin(log: &mut RecordedWrites<'_>, base: u64, end: u64) -> Option<Origin> {
    let len = end.checked_sub(base).filter(|&len| len != 0)?;
    Some(Origin { prefix: log.prefix(), read: ReadVersion::Ordered(Resource::Buffer), source: GuestRange { base, len } })
}

pub(super) fn transfer_clear(
    rec: &dyn super::Recorder, entry: &Entry, range: vk::ImageSubresourceRange, source: Option<(u64, u64)>,
) {
    if rec.failed().is_none() && let Some(mut log) = rec.writer_log().and_then(|writer| writer.recorded(None)) {
        let origin = source.and_then(|(start, end)| buffer_origin(&mut log, start, end));
        resident(&mut log, entry, ImageWrite { range, area: None, channels: None, strength: Strength::Definite }, origin);
    }
}

struct Cell<'a> {
    layout: &'a NativeLayout,
    mip: usize,
    layer: u32,
    base: u64,
}

impl Cell<'_> {
    fn offset(&self, x: u32, y: u32, z: u32, sample: u32) -> u64 {
        let layout = self.layout;
        let slice = u64::from(self.layer) * layout.slice_size;
        if let Some(ms) = &layout.msaa {
            ms.offset(self.layer, x, y, sample) - slice
        } else if layout.thick.is_some() {
            layout.offset_3d_mip(self.mip, x, y, z)
        } else {
            layout.offset(self.mip, self.layer, x, y) - slice
        }
    }

    fn extent(&self) -> (u32, u32, u32) {
        let m = &self.layout.mips[self.mip];
        (m.width, m.height, self.layout.thick.as_ref().map_or(1, |t| t.mip_depth[self.mip]))
    }

    fn blocks(&self) -> (u32, u32, u32, u64) {
        let l = self.layout;
        if let Some(ms) = &l.msaa {
            (ms.block_w, ms.block_h, 1, 1 << 16)
        } else {
            (l.block_w, l.block_h, l.thick.as_ref().map_or(1, |t| t.block_d), 1 << l.block_log2)
        }
    }

    /// The block base uses the same macro offset and slab as the layout.
    /// Its in-block address bits come from the layout's AddrLib masks.
    fn block_start(&self, x: u32, y: u32, z: u32, block_bytes: u64) -> u64 {
        let slab = self.layout.thick.as_ref().map_or(0, |t| u64::from(z / t.block_d) * t.chain_slice * u64::from(t.block_d));
        let start = self.layout.mips[self.mip].offset + slab;
        start + ((self.offset(x, y, z, 0) - start) & !(block_bytes - 1))
    }

    fn runs(&self, area: Option<CoverRect>, lanes: u32, clip: Range<u64>) -> Result<Vec<Range<u64>>, &'static str> {
        if lanes == 0 || clip.is_empty() { return Ok(Vec::new()); }
        let (width, height, depth) = self.extent();
        let Some((x0, y0, x1, y1)) = cover::clip(area.unwrap_or((0, 0, width, height)), (width, height)) else { return Ok(Vec::new()) };
        let l = self.layout;
        let bytes = 1u32 << l.elem_log2;
        let full = lanes == (1 << bytes) - 1;
        let mut passed = Runs { values: Vec::new(), clip, base: self.base, work: MAX_EDGE_ELEMENTS };
        if l.linear && full {
            let mip = &l.mips[self.mip];
            if x0 == 0 && x1 == mip.pitch {
                let start = self.offset(0, y0, 0, 0);
                let len = u64::from(y1 - y0) * u64::from(mip.pitch) * u64::from(bytes);
                passed.add(start..start + len)?;
            } else {
                for y in y0..y1 {
                    let start = self.offset(x0, y, 0, 0);
                    passed.add(start..start + u64::from(x1 - x0) * u64::from(bytes))?;
                }
            }
            return Ok(passed.values);
        }
        let samples = l.msaa.as_ref().map_or(1, |ms| ms.frags);
        if l.linear || l.mips[self.mip].tail.is_some() {
            passed.elements((x0, y0, x1, y1), 0..depth, samples, |x, y, z, s| self.offset(x, y, z, s), lanes)?;
            return Ok(passed.sorted());
        }
        let (bw, bh, bd, block_bytes) = self.blocks();
        if block_bytes > 1 << 16 { return Err(LAYOUT_UNPROVED); }
        let mut bits = BlockBits::default();
        for bz in 0..depth.div_ceil(bd) {
            for by in (y0 / bh)..y1.div_ceil(bh) {
                for bx in (x0 / bw)..x1.div_ceil(bw) {
                    let (x, y, z) = (bx * bw, by * bh, bz * bd);
                    let start = self.block_start(x, y, z, block_bytes);
                    if start >= passed.clip.end || start + block_bytes <= passed.clip.start {
                        continue;
                    }
                    let rect = (x.max(x0), y.max(y0), (x + bw).min(x1), (y + bh).min(y1));
                    let zs = z..(z + bd).min(depth);
                    // A complete native tile occupies one block: the layout
                    // is injective over its elements including all samples.
                    if full && rect == (x, y, x + bw, y + bh) && zs.end == z + bd
                        && u64::from(bw) * u64::from(bh) * u64::from(bd) * u64::from(samples) * u64::from(bytes) == block_bytes
                    {
                        passed.add(start..start + block_bytes)?;
                        continue;
                    }
                    passed.charge(rect, &zs, samples)?;
                    for zz in zs {
                        for yy in rect.1..rect.3 {
                            for xx in rect.0..rect.2 {
                                for s in 0..samples {
                                    let relative = self.offset(xx, yy, zz, s) - start;
                                    bits.mark(relative, lanes);
                                }
                            }
                        }
                    }
                    bits.drain(start, block_bytes, &mut passed)?;
                }
            }
        }
        Ok(passed.sorted())
    }
}

struct Runs {
    values: Vec<Range<u64>>,
    clip: Range<u64>,
    base: u64,
    work: u32,
}

impl Runs {
    fn add(&mut self, range: Range<u64>) -> Result<(), &'static str> {
        let lo = range.start.max(self.clip.start);
        let hi = range.end.min(self.clip.end);
        if lo >= hi {
            return Ok(());
        }
        let lo = self.base.checked_add(lo).ok_or(LAYOUT_UNPROVED)?;
        let hi = self.base.checked_add(hi).ok_or(LAYOUT_UNPROVED)?;
        if let Some(last) = self.values.last_mut().filter(|last| last.start <= lo && lo <= last.end) {
            last.end = last.end.max(hi);
        } else if self.values.len() == MAX_RUNS {
            return Err(MASK_LIMIT);
        } else {
            self.values.push(lo..hi);
        }
        Ok(())
    }

    fn charge(&mut self, rect: CoverRect, z: &Range<u32>, samples: u32) -> Result<(), &'static str> {
        let count = (rect.2 - rect.0).saturating_mul(rect.3 - rect.1).saturating_mul(z.end - z.start).saturating_mul(samples);
        self.work = self.work.checked_sub(count).ok_or(MASK_LIMIT)?;
        Ok(())
    }

    fn elements(&mut self, rect: CoverRect, z: Range<u32>, samples: u32, offset: impl Fn(u32, u32, u32, u32) -> u64, lanes: u32) -> Result<(), &'static str> {
        self.charge(rect, &z, samples)?;
        for z in z {
            for y in rect.1..rect.3 {
                for x in rect.0..rect.2 {
                    for sample in 0..samples {
                        let at = offset(x, y, z, sample);
                        let mut mask = lanes;
                        while mask != 0 {
                            let start = mask.trailing_zeros();
                            let len = (mask >> start).trailing_ones();
                            self.add(at + u64::from(start)..at + u64::from(start + len))?;
                            mask &= !(((1 << len) - 1) << start);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn sorted(mut self) -> Vec<Range<u64>> {
        self.values.sort_unstable_by_key(|r| r.start);
        let mut count = 0;
        for i in 0..self.values.len() {
            if count > 0 && self.values[count - 1].end >= self.values[i].start {
                self.values[count - 1].end = self.values[count - 1].end.max(self.values[i].end);
            } else {
                self.values[count] = self.values[i].clone();
                count += 1;
            }
        }
        self.values.truncate(count);
        self.values
    }
}

/// One bit per byte of a partial tile (AddrLib's largest admitted block is
/// 64 KiB). Mark the addressed lanes, then visit coalesced physical runs.
struct BlockBits([u64; 1024]);

impl Default for BlockBits {
    fn default() -> Self { Self([0; 1024]) }
}

impl BlockBits {
    fn mark(&mut self, relative: u64, lanes: u32) {
        // Every admitted element is aligned to its power-of-two size (<=16).
        self.0[(relative / 64) as usize] |= u64::from(lanes) << (relative % 64);
    }

    fn drain(&mut self, block: u64, bytes: u64, runs: &mut Runs) -> Result<(), &'static str> {
        for (i, word) in self.0[..bytes.div_ceil(64) as usize].iter_mut().enumerate() {
            let mut mask = std::mem::take(word);
            let start = block + i as u64 * 64;
            while mask != 0 {
                let first = mask.trailing_zeros();
                let end = first + (mask >> first).trailing_ones();
                runs.add(start + u64::from(first)..start + u64::from(end))?;
                mask &= u64::MAX.checked_shl(end).unwrap_or(0);
            }
        }
        Ok(())
    }
}

fn publish(
    log: &mut RecordedWrites<'_>, resource: Resource, envelope: Range<u64>,
    proof: Result<Vec<Range<u64>>, &'static str>, strength: Strength, origin: Option<Origin>,
) {
    match proof {
        Ok(runs) if runs.len() == 1 => log.push(Extent::Exact(runs[0].clone()), strength, resource, origin),
        Ok(runs) if !runs.is_empty() => log.push(Extent::Masked { envelope, runs: &runs }, strength, resource, origin),
        Ok(_) => {}
        Err(reason) => log.push(Extent::Conservative { envelope, reason }, Strength::May, resource, origin),
    }
}

/// Map a recorded tile scatter to its actual guest lanes. The clips are the
/// same kernel operands that exclude newer buffer writes. All sample jobs of
/// this subresource were recorded before the caller can publish any of them.
pub(super) fn scatter(
    log: &mut RecordedWrites<'_>, image: vk::Image, aspect: vk::ImageAspectFlags, layout: &NativeLayout,
    mip: u32, layer: u32, range: GuestRange, clip: Range<u64>, prefix: WriterPrefix,
) {
    let Some(start) = range.base.checked_add(clip.start) else { log.unknown(); return };
    let Some(end) = range.base.checked_add(clip.end) else { log.unknown(); return };
    let cell = Cell { layout, mip: mip as usize, layer, base: range.base };
    let origin = Origin {
        prefix,
        read: ReadVersion::Ordered(resource(image, aspect, mip, layer, Home::Resident)),
        source: GuestRange { base: start, len: end - start },
    };
    let lanes = (1 << (1 << layout.elem_log2)) - 1;
    publish(log, resource(image, aspect, mip, layer, Home::Arena), start..end,
        cell.runs(None, lanes, clip), Strength::Definite, Some(origin));
}

/// Vulkan Formats defines packed component bit order and unpacked RGBA/BGRA
/// byte order. For packed formats a shared byte is a possible write when any
/// of its bits belongs to an enabled component. This is a MAY mask.
fn color_lanes(format: vk::Format, channels: u8) -> Option<u32> {
    use vk::Format as F;
    let color = format_table::color(format)?;
    let present = (1 << color.channels) - 1;
    let channels = channels & present;
    if channels == present { return Some((1 << color.block.bytes) - 1); }
    let bits = match format {
        F::B10G11R11_UFLOAT_PACK32 => [(0, 11), (11, 11), (22, 10), (0, 0)],
        F::E5B9G9R9_UFLOAT_PACK32 => return Some(if channels == 0 { 0 } else { 15 }),
        F::A2B10G10R10_UNORM_PACK32 | F::A2B10G10R10_UINT_PACK32 | F::A2B10G10R10_SNORM_PACK32
        | F::A2B10G10R10_USCALED_PACK32 | F::A2B10G10R10_SSCALED_PACK32 | F::A2B10G10R10_SINT_PACK32 =>
            [(0, 10), (10, 10), (20, 10), (30, 2)],
        F::A2R10G10B10_UNORM_PACK32 | F::A2R10G10B10_UINT_PACK32 => [(20, 10), (10, 10), (0, 10), (30, 2)],
        F::B5G6R5_UNORM_PACK16 => [(0, 5), (5, 6), (11, 5), (0, 0)],
        F::A4B4G4R4_UNORM_PACK16 => [(0, 4), (4, 4), (8, 4), (12, 4)],
        F::R4G4B4A4_UNORM_PACK16 => [(12, 4), (8, 4), (4, 4), (0, 4)],
        F::A1B5G5R5_UNORM_PACK16_KHR => [(0, 5), (5, 5), (10, 5), (15, 1)],
        F::A1R5G5B5_UNORM_PACK16 => [(10, 5), (5, 5), (0, 5), (15, 1)],
        F::R5G5B5A1_UNORM_PACK16 => [(11, 5), (6, 5), (1, 5), (0, 1)],
        F::B8G8R8A8_UNORM | F::B8G8R8A8_SNORM | F::B8G8R8A8_UINT | F::B8G8R8A8_SINT
        | F::B8G8R8A8_USCALED | F::B8G8R8A8_SSCALED | F::B8G8R8A8_SRGB => [(16, 8), (8, 8), (0, 8), (24, 8)],
        _ if !color.compressed() && color.block.bytes % u32::from(color.channels) == 0 => {
            let n = 8 * color.block.bytes / u32::from(color.channels);
            [(0, n), (n, n), (2 * n, n), (3 * n, n)]
        }
        _ => return None,
    };
    Some(bits.into_iter().enumerate().filter(|&(i, (_, size))| size != 0 && channels & (1 << i) != 0)
        .fold(0, |mask, (_, (shift, size))| mask | (((1 << (shift + size).div_ceil(8)) - 1) & !((1 << (shift / 8)) - 1))))
}

pub(super) fn resident(log: &mut RecordedWrites<'_>, e: &Entry, write: ImageWrite, origin: Option<Origin>) {
    let range = write.range;
    let aspects = range.aspect_mask & e.aspect;
    for aspect in [vk::ImageAspectFlags::COLOR, vk::ImageAspectFlags::DEPTH, vk::ImageAspectFlags::STENCIL] {
        if !aspects.contains(aspect) {
            continue;
        }
        let stencil = if aspect == vk::ImageAspectFlags::STENCIL { e.depth_layout.and_then(|layout| layout.stencil) } else { None };
        let stencil_layout = stencil.and_then(|plane| plane.remap_reference_layout().ok());
        let layout = if aspect == vk::ImageAspectFlags::STENCIL { stencil_layout.as_ref() } else { e.layout.as_ref().ok() };
        let lanes = layout.and_then(|layout| {
            if let Some((format, mask)) = write.channels {
                if layout.repack { return None; }
                color_lanes(format, mask)
            } else {
                Some((1 << (1 << layout.elem_log2)) - 1)
            }
        });
        for layer in range.base_array_layer..range.base_array_layer.saturating_add(range.layer_count).min(e.layers) {
            for mip in range.base_mip_level..range.base_mip_level.saturating_add(range.level_count).min(e.levels) {
                if !log.active() { return; }
                let address = if aspect == vk::ImageAspectFlags::STENCIL {
                    stencil.and_then(|plane| plane.layer_range(layer)).or_else(|| e.stencil.map(|(base, len)| GuestRange { base, len }))
                } else {
                    e.range.map(|(base, len)| {
                        layout.map_or(GuestRange { base, len }, |l| GuestRange {
                            base: base + u64::from(layer) * l.slice_size, len: l.slice_size,
                        })
                    })
                };
                let Some(address) = address else { log.unknown(); continue };
                let Some(end) = address.base.checked_add(address.len) else { log.unknown(); continue };
                let res = resource(e.image, aspect, mip, layer, Home::Resident);
                if write.strength == Strength::May && write.channels.is_none() && write.area.is_none() {
                    let (start, end) = if aspect != vk::ImageAspectFlags::STENCIL && !e.volume {
                        e.cell_span(mip, layer).unwrap_or((address.base, end))
                    } else {
                        (address.base, end)
                    };
                    log.push(Extent::Unresolved(start..end), Strength::May, res, origin);
                    continue;
                }
                let proof = match (layout, lanes) {
                    (Some(l), Some(lanes)) if l.mips.get(mip as usize).is_some() && address.len == l.slice_size => {
                        let cell = Cell { layout: l, mip: mip as usize, layer, base: address.base };
                        cell.runs(write.area, lanes, 0..address.len)
                    }
                    _ => Err(LAYOUT_UNPROVED),
                };
                publish(log, res, address.base..end, proof, write.strength, origin);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::super::detile::SurfaceDesc;

    fn byte_set(runs: &[Range<u64>], size: usize) -> Vec<u8> {
        let mut covered = vec![0; size];
        for run in runs {
            let bytes = &mut covered[run.start as usize..run.end as usize];
            assert!(bytes.iter().all(|&b| b == 0));
            bytes.fill(0xa5);
        }
        covered
    }

    #[test]
    fn writer_log_scatter_masks_cover_only_each_mips_texels_and_the_owned_byte_lanes() {
        for (sw, format, levels) in [(0, 56, 1), (1, 1, 1), (5, 14, 4), (9, 170, 4), (27, 56, 4)] {
            let layout = NativeLayout::for_game(&SurfaceDesc {
                sw_mode: sw, format, width: 33, height: 19, levels, slices: 2, linear_pitch: (sw == 0).then_some(64),
            }).unwrap();
            let ss = layout.slice_size;
            for (mip, m) in layout.mips.iter().enumerate() {
                let bytes = 1usize << layout.elem_log2;
                let tight = vec![0xa5; m.width as usize * m.height as usize * bytes];
                let mut oracle = vec![0; (2 * ss) as usize];
                layout.tile_mip(&tight, mip, 1, &mut oracle).unwrap();
                let first = oracle.iter().position(|&v| v != 0).unwrap() as u64 - ss;
                let last = oracle.iter().rposition(|&v| v != 0).unwrap() as u64 - ss + 1;
                let clip = first + 1..last - 1;
                let cell = Cell { layout: &layout, mip, layer: 1, base: ss };
                let runs = cell.runs(None, (1 << bytes) - 1, clip.clone()).unwrap();
                oracle[..(ss + clip.start) as usize].fill(0);
                oracle[(ss + clip.end) as usize..].fill(0);
                assert_eq!(byte_set(&runs, oracle.len()), oracle, "mode {sw}, mip {mip}");
            }
        }
    }

    #[test]
    fn writer_log_masks_keep_all_msaa_samples_volume_slices_and_packed_colour_lanes() {
        let desc = SurfaceDesc { sw_mode: 27, format: 56, width: 123, height: 81, levels: 1, slices: 2, linear_pitch: None };
        for samples in [2, 4, 8] {
            let layout = NativeLayout::for_game_msaa(&desc, samples).unwrap();
            let cell = Cell { layout: &layout, mip: 0, layer: 1, base: 0 };
            let mut oracle = vec![0; layout.slice_size as usize];
            let ms = layout.msaa.as_ref().unwrap();
            let rect = (0, 0, 119, 74);
            for y in rect.1..rect.3 {
                for x in rect.0..rect.2 {
                    for sample in 0..samples {
                        let byte = (ms.offset(1, x, y, sample) - layout.slice_size) as usize;
                        oracle[byte..byte + 4].fill(0xa5);
                    }
                }
            }
            let runs = cell.runs(Some(rect), 15, 0..layout.slice_size).unwrap();
            assert_eq!(byte_set(&runs, oracle.len()), oracle, "{samples} samples");
        }
        for sw_mode in [9, 27] {
            let layout = NativeLayout::for_game_3d(&SurfaceDesc { sw_mode, width: 21, height: 13, slices: 7, levels: 2, ..desc }).unwrap();
            for mip in 0..2 {
                let cell = Cell { layout: &layout, mip, layer: 0, base: 0 };
                let (w, h, d) = cell.extent();
                let mut oracle = vec![0; layout.slice_size as usize];
                let tight = vec![0xa5; (w * h * d * 4) as usize];
                layout.tile_volume_mip(&tight, mip, &mut oracle).unwrap();
                let runs = cell.runs(None, 15, 0..layout.slice_size).unwrap();
                assert_eq!(byte_set(&runs, oracle.len()), oracle, "volume mode {sw_mode}, mip {mip}");
            }
        }
        use vk::Format as F;
        assert_eq!(color_lanes(F::R8G8B8A8_UNORM, 5), Some(0b0101));
        assert_eq!(color_lanes(F::B8G8R8A8_UNORM, 1), Some(0b0100));
        assert_eq!(color_lanes(F::A2B10G10R10_UNORM_PACK32, 2), Some(0b0110));
        assert_eq!(color_lanes(F::A2B10G10R10_UNORM_PACK32, 8), Some(0b1000));
        assert_eq!(color_lanes(F::A2R10G10B10_UNORM_PACK32, 15), Some(0b1111));
    }
}
