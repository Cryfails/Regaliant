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
//! bind, one storage view (made once), two barriers and one dispatch for each rectangle of the pixels (at most [`metaclear::AREA_RECT_CAP`] for one fill piece), each
//! invocation reading and writing every sample of one pixel.

use super::*;
use super::planes::SampleGather;
use super::target_spec::{COLOR_CLEAR_CHANGED, target_fill_placement};

/// The dispatches of one gather: a job for each rectangle of its pixels, in order.
pub(super) fn jobs_of(g: &SampleGather, samples: u32) -> Vec<msaaimg::GatherJob> {
    g.rects.iter().map(|r| msaaimg::GatherJob { x: r.x, y: r.y, width: r.w, height: r.h, layer: r.layer, frags: samples, map: g.map.nibbles, step: g.step }).collect()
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
        let jobs: Vec<msaaimg::GatherJob> = gathers.iter().flat_map(|g| jobs_of(g, t.samples)).collect();
        msaaimg::record_gather(cmd, view, &jobs)?;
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
}
