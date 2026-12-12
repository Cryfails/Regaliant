//! The samples of a multisampled colour target, put through the map an FMASK holds (or the map CMASK "FMASK cleared to 0" means), the PC way.
//!
//! An FMASK is a 1 sample surface of sample indices: "8x MSAA stores 8 4-bit sample indices ... that map logical samples to physical samples, 4x MSAA stores 4 2-bit
//! sample indices, and 2x MSAA stores 2 1-bit sample indices" (Mesa `ac_descriptors.h`); the CMASK code `CMASK_MSAA_FMASK_CLEAR_0_*` is the state "FMASK cleared to 0:
//! all logical samples map to physical sample 0". A fill of the plane that is no identity map changes what each logical sample reads: logical sample `i` of a pixel
//! now holds what physical sample `map[i]` held. The engine's image keeps every sample as a texel of its own (the layout `MsaaLayout` makes), so the PS5's result is
//! a gather over the samples of each pixel the filled metadata blocks cover: one compute dispatch for each rectangle of those pixels (`rdna::kernels::msaa_sample_gather`,
//! `OpImageRead` and `OpImageWrite` with the `Sample` operand on a multisampled storage image, Vulkan `shaderStorageImageMultisample`; the same device feature the
//! engine's multisampled image store and load kernels need). The pixels of a metadata block are `metaclear::blocks_area` (addrlib: `blkIndex = yb * pitchInBlock + xb`).
//! Without the feature the gather has no PC way on that device: `image_msaa_storage_unsupported` (the device's report, never a card name).
//!
//! Cost: nothing unless a fill that is no identity map is pending over a bound target's FMASK, or its CMASK says FMASK cleared with no DCC clear beside it. Then, per
//! bind, one storage view (made once), two barriers and one dispatch for each rectangle of the pixels, each invocation reading and writing every sample of one pixel. A gather over more than
//! [`msaaimg::GATHER_RECT_DISPATCHES`] rectangles is the region form instead ([`region_jobs_of`]): one dispatch for each array layer it reaches over the bounding rectangle of the layer's
//! rectangles with a mask of the cells the CPU decided (one bit a cell: at most 1 MiB for a 4K picture of 1 pixel cells, 16 KiB of 8 by 8 pixel tiles), uploaded by the transfer queue, the
//! invocations outside the mask returning at once. Native: the mask is the engine's own list of pixels; Vulkan's compute dispatch and storage buffer serve it.

use super::*;
use super::planes::SampleGather;
use super::target_spec::{COLOR_CLEAR_CHANGED, target_fill_placement};

/// The dispatches of one gather: a job for each rectangle of its pixels, in order.
pub(super) fn jobs_of(g: &SampleGather, samples: u32) -> Vec<msaaimg::GatherJob> {
    g.rects.iter().map(|r| msaaimg::GatherJob { x: r.x, y: r.y, width: r.w, height: r.h, layer: r.layer, frags: samples, map: g.map.nibbles, step: g.step }).collect()
}

/// The region form of one gather over more than [`msaaimg::GATHER_RECT_DISPATCHES`] rectangles: for each array layer the gather reaches, the dispatch over the bounding rectangle of the
/// layer's rectangles and the mask of the cells inside them. The cell is the coarsest power of two (at most 256 pixels) every rectangle edge is a multiple of (an edge at the picture's own
/// extent is no constraint: the cell is cut there too), so the mask bit of a cell is set exactly when its pixels are in a rectangle; for the lanes of a quad (`step` 2) the cell is the 2 by 2 quad
/// a lane pixel is one of. `None` when the rectangles are no such grid (a `step` other than 1 and 2, or rectangles of one gather that do not share the lane's pixel parity): the caller
/// keeps the rectangle form. Cost: a pass over the rectangles and one bit for each cell of the picture.
pub(super) fn region_jobs_of(g: &SampleGather, samples: u32, width: u32, height: u32) -> Option<Vec<RegionJob>> {
    if !matches!(g.step, 1 | 2) || g.rects.iter().any(|r| r.w == 0 || r.h == 0) {
        return None;
    }
    let step = g.step;
    let mut layers: Vec<u32> = g.rects.iter().map(|r| r.layer).collect();
    layers.sort_unstable();
    layers.dedup();
    let log = |edges: &mut dyn Iterator<Item = u32>, extent: u32| -> u32 {
        // The lowest set bit any edge short of the picture's extent has, at most 8 (a 256 pixel cell).
        edges.filter(|&e| e != extent).fold(0u32, |a, e| a | e).trailing_zeros().min(8)
    };
    let mut out = Vec::with_capacity(layers.len());
    for layer in layers {
        let rects: Vec<&metaclear::AreaRect> = g.rects.iter().filter(|r| r.layer == layer).collect();
        let (x0, y0) = (rects.iter().map(|r| r.x).min()?, rects.iter().map(|r| r.y).min()?);
        let (x1, y1) = (rects.iter().map(|r| r.x + (r.w - 1) * step).max()?, rects.iter().map(|r| r.y + (r.h - 1) * step).max()?);
        if rects.iter().any(|r| (r.x - x0) % step != 0 || (r.y - y0) % step != 0) {
            return None;
        }
        let (cwl, chl) = if step == 2 {
            (1, 1)
        } else {
            (log(&mut rects.iter().flat_map(|r| [r.x, r.x + r.w]), width), log(&mut rects.iter().flat_map(|r| [r.y, r.y + r.h]), height))
        };
        let (cols, rows) = (width.div_ceil(1 << cwl), height.div_ceil(1 << chl));
        let mut mask = vec![0u32; (u64::from(cols) * u64::from(rows)).div_ceil(32) as usize];
        for r in &rects {
            let (cx0, cx1) = (r.x >> cwl, (r.x + (r.w - 1) * step) >> cwl);
            let (cy0, cy1) = (r.y >> chl, (r.y + (r.h - 1) * step) >> chl);
            for cy in cy0..=cy1.min(rows - 1) {
                for cx in cx0..=cx1.min(cols - 1) {
                    let bit = u64::from(cy) * u64::from(cols) + u64::from(cx);
                    mask[(bit >> 5) as usize] |= 1 << (bit & 31);
                }
            }
        }
        let job = msaaimg::GatherJob { x: x0, y: y0, width: (x1 - x0) / step + 1, height: (y1 - y0) / step + 1, layer, frags: samples, map: g.map.nibbles, step };
        out.push(RegionJob { job, cell_w_log2: cwl, cell_h_log2: chl, cols, mask });
    }
    Some(out)
}

/// A region dispatch before its mask has a buffer: what [`msaaimg::MaskedJob`] is made of.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct RegionJob {
    pub job: msaaimg::GatherJob,
    pub cell_w_log2: u32,
    pub cell_h_log2: u32,
    pub cols: u32,
    pub mask: Vec<u32>,
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// The gathers `meta_aux_pending` and `meta_cmask_unchanged` decided for the colour target bound at `slot`: recorded now, before the pass that draws into the
    /// target. A gather the device cannot run (or a command the recorder has none for) names the image, as every fill that is no clear.
    pub(in crate::gpu::native_frame::images) fn record_sample_gathers(&mut self, io: &mut Io<'_>, slot: u32, t: &TargetSpec, gathers: Vec<SampleGather>) {
        if gathers.is_empty() {
            return;
        }
        if let Err(why) = self.gather_samples(io, slot, t, &gathers) {
            for g in &gathers {
                let f = g.fill;
                self.fill_line(format!("meta fill #{} {} {:#x}+{:#x} word {:#010x}: target {:#x} {:?} not cleared ({why})", f.index, g.plane, f.lo, f.hi - f.lo, f.word, t.base, t.format));
            }
            self.meta_unresolved(t.base, why);
        }
    }

    fn gather_samples(&mut self, io: &mut Io<'_>, slot: u32, t: &TargetSpec, gathers: &[SampleGather]) -> Result<(), &'static str> {
        let (image, aspect) = match self.active.surfaces.get(&t.base) {
            Some(e) if e.samples == t.samples && e.aspect.contains(vk::ImageAspectFlags::COLOR) && e.layers >= t.layers => {
                if !e.msaa_storage || !msaaimg::gather_available() {
                    return Err(name::IMAGE_MSAA_STORAGE);
                }
                (e.image, e.aspect)
            }
            _ => return Err(metaclear::name::EXTENT_UNPROVEN),
        };
        // Each fill is a recorded guest buffer producer: the recorder attaches its submission dependency before the gather.
        for g in gathers {
            let source = target_fill_placement::<false>(io.arena, GuestRange { base: g.fill.lo, len: g.fill.hi - g.fill.lo }, slot as u8, None)?;
            io.rec.buffer_use(source, Use::Read);
        }
        let view = self.msaa_storage_view(t.base)?;
        io.rec.image_use(image, aspect, Use::Write);
        let cmd = io.rec.cmd();
        if let Some(why) = io.rec.failed().or_else(|| (cmd == vk::CommandBuffer::null()).then_some(COLOR_CLEAR_CHANGED)) {
            return Err(why);
        }
        // A gather over more than `GATHER_RECT_DISPATCHES` rectangles is one masked dispatch for each layer (`region_jobs_of`), the others one dispatch for each rectangle.
        let mut steps: Vec<msaaimg::GatherStep> = Vec::new();
        for g in gathers {
            let regions = if g.rects.len() > msaaimg::GATHER_RECT_DISPATCHES { region_jobs_of(g, t.samples, t.width, t.height) } else { None };
            match regions {
                Some(regions) => {
                    for r in regions {
                        let buffer = self.gather_mask_buffer(r.mask.len())?;
                        steps.push(msaaimg::GatherStep::Masked(msaaimg::MaskedJob { job: r.job, cell_w_log2: r.cell_w_log2, cell_h_log2: r.cell_h_log2, cols: r.cols, mask: r.mask, buffer }));
                    }
                }
                None => steps.extend(jobs_of(g, t.samples).into_iter().map(msaaimg::GatherStep::Rect)),
            }
        }
        msaaimg::record_gather(cmd, view, &steps)?;
        // The pixels' samples changed in place: written, nothing proven about what they now hold beyond what they held.
        for g in gathers {
            let f = g.fill;
            if D::WHAT_IF && let Some(mut log) = io.rec.writer_log().and_then(|w| w.recorded(None)) {
                let origin = writer_spans::buffer_origin(&mut log, f.lo, f.hi);
                if let Some(e) = self.active.surfaces.get(&t.base) {
                    for r in &g.rects {
                        let mut write = writer_spans::ImageWrite::new(vk::ImageAspectFlags::COLOR, 0, (r.layer, 1), issue::allwhy::writer_log::Strength::May);
                        // The pixels the rectangle's gather reaches: `step` apart, the last one `(w - 1) * step` in.
                        write.area = Some((r.x, r.y, r.x + (r.w - 1) * g.step + 1, r.y + (r.h - 1) * g.step + 1));
                        writer_spans::resident(&mut log, e, write, origin);
                    }
                }
            }
            let mut last = None;
            for r in &g.rects {
                if last != Some(r.layer) {
                    last = Some(r.layer);
                    ImageStore::mark_written_cover(self, t.base, 0, 0, (r.layer, 1), Must::Nothing);
                }
            }
            self.fill_line(format!("meta fill #{} {} {:#x}+{:#x} word {:#010x}: target {:#x} {:?} samples gathered through map {:#010x} in {} rectangles of the blocks it holds",
                f.index, g.plane, f.lo, f.hi - f.lo, f.word, t.base, t.format, g.map.nibbles, g.rects.len()));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use metaclear::{AreaRect, MetaFill, SampleMap};

    /// covcb2m3: a gather is one dispatch a rectangle of pixels, each with the map and sample count; no rectangle is dropped or merged across layers.
    #[test]
    fn covcb2m3_a_gather_is_a_job_for_each_rectangle() {
        let rects = vec![AreaRect { layer: 0, x: 0, y: 0, w: 256, h: 256 }, AreaRect { layer: 1, x: 256, y: 512, w: 100, h: 7 }];
        let g = SampleGather { fill: MetaFill { lo: 0, hi: 0x20000, word: 0, index: 0 }, plane: "fmask", map: SampleMap::zero(4), step: 1, rects: rects.clone() };
        assert_eq!(jobs_of(&g, 4), vec![
            msaaimg::GatherJob { x: 0, y: 0, width: 256, height: 256, layer: 0, frags: 4, map: 0, step: 1 },
            msaaimg::GatherJob { x: 256, y: 512, width: 100, height: 7, layer: 1, frags: 4, map: 0, step: 1 }]);
        // A lane of the quads of FMASK byte elements: the same rectangles, every second pixel.
        let g = SampleGather { step: 2, ..g };
        assert!(jobs_of(&g, 4).iter().all(|j| j.step == 2));
    }

    /// covcb2m5: a gather over the limit is one masked dispatch for each layer: the bounding rectangle is exact, and the mask has a bit for exactly the cells of the rectangles.
    #[test]
    fn covcb2m5_a_gather_over_the_limit_is_one_masked_dispatch_a_layer() {
        // 8 by 8 pixel tiles in a checker over a 3840 by 2160 picture on layer 1 (more than the limit), and a lone rectangle on layer 0.
        let mut rects = vec![AreaRect { layer: 0, x: 16, y: 8, w: 24, h: 8 }];
        for ty in 0..270u32 {
            for tx in 0..480u32 {
                if (tx + ty) % 2 == 0 {
                    rects.push(AreaRect { layer: 1, x: tx * 8, y: ty * 8, w: 8, h: 8 });
                }
            }
        }
        assert!(rects.len() > msaaimg::GATHER_RECT_DISPATCHES);
        let g = SampleGather { fill: MetaFill { lo: 0, hi: 0x20000, word: 0, index: 0 }, plane: "cmask", map: SampleMap::zero(4), step: 1, rects: rects.clone() };
        let regions = region_jobs_of(&g, 4, 3840, 2160).expect("a grid of tiles");
        assert_eq!(regions.len(), 2, "one dispatch for each layer");
        let l0 = &regions[0];
        assert_eq!(l0.job, msaaimg::GatherJob { x: 16, y: 8, width: 24, height: 8, layer: 0, frags: 4, map: 0, step: 1 });
        // layer 0's edges 16, 40, 8, 16: the coarsest cell they share is 8 pixels.
        assert_eq!((l0.cell_w_log2, l0.cell_h_log2), (3, 3));
        let l1 = &regions[1];
        assert_eq!(l1.job, msaaimg::GatherJob { x: 0, y: 0, width: 3840, height: 2160, layer: 1, frags: 4, map: 0, step: 1 });
        assert_eq!((l1.cell_w_log2, l1.cell_h_log2, l1.cols), (3, 3, 480));
        // The mask's bits are the tiles of the checker, and nothing else.
        for ty in 0..270u32 {
            for tx in 0..480u32 {
                let bit = (ty * 480 + tx) as usize;
                assert_eq!(l1.mask[bit >> 5] >> (bit & 31) & 1 == 1, (tx + ty) % 2 == 0, "tile {tx},{ty}");
            }
        }
        // The pixels of the masked dispatch (bounding rectangle and mask) are exactly the pixels of the rectangles.
        let pixels = |r: &RegionJob| -> u64 {
            let (cw, ch) = (1u64 << r.cell_w_log2, 1u64 << r.cell_h_log2);
            r.mask.iter().map(|w| u64::from(w.count_ones())).sum::<u64>() * cw * ch
        };
        assert_eq!(pixels(l0), 24 * 8);
        assert_eq!(pixels(l1), rects.iter().filter(|r| r.layer == 1).map(|r| u64::from(r.w) * u64::from(r.h)).sum::<u64>());
        // A lane of the quads (step 2): the cell is the quad, the bounding rectangle counts lane pixels.
        let lane = SampleGather { step: 2, rects: vec![AreaRect { layer: 0, x: 1, y: 3, w: 4, h: 2 }, AreaRect { layer: 0, x: 11, y: 7, w: 2, h: 3 }], ..g.clone() };
        let r = region_jobs_of(&lane, 4, 64, 64).unwrap();
        assert_eq!(r[0].job, msaaimg::GatherJob { x: 1, y: 3, width: 7, height: 5, layer: 0, frags: 4, map: 0, step: 2 });
        assert_eq!((r[0].cell_w_log2, r[0].cell_h_log2), (1, 1));
        // The edge at the picture's extent is no constraint: a rectangle cut by the picture still has the cell its other edges give. Across: edges 24 and 36, 36 is the extent, so 24 gives
        // 3 (8 pixel cells), 5 cells in a row. Down: edges 0 and 8, 8 is the extent and 0 is a multiple of every cell, so no edge constrains and the cell is the 256 pixel maximum (log2 8),
        // cut by the picture's 8 rows: its one row of cells holds exactly the rectangle's pixels.
        let cut = SampleGather { rects: vec![AreaRect { layer: 0, x: 24, y: 0, w: 12, h: 8 }], ..g.clone() };
        let r = region_jobs_of(&cut, 4, 36, 8).unwrap();
        assert_eq!((r[0].cell_w_log2, r[0].cell_h_log2, r[0].cols), (3, 8, 5));
        assert_eq!(r[0].mask, vec![0b11000]);
        // A step the kernel has no lane for stays the rectangle form.
        assert!(region_jobs_of(&SampleGather { step: 3, ..g.clone() }, 4, 3840, 2160).is_none());
        // At or under the limit the jobs are the rectangles' (unchanged).
        let few = SampleGather { rects: rects[..msaaimg::GATHER_RECT_DISPATCHES].to_vec(), ..g };
        assert_eq!(jobs_of(&few, 4).len(), msaaimg::GATHER_RECT_DISPATCHES);
    }
}
