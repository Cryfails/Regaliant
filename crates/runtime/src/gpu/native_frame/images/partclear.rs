//! A fill of some of a colour target's metadata blocks (CMASK or DCC): the pixels of those blocks, cleared the PC way.
//!
//! A fill that holds the whole metadata of a target (or of the bound slices) is a clear of the whole image: `plan_color_clear`, applied as the pass's
//! load clear. A fill of part of the metadata changes the tiles it holds only. Metadata is cut into blocks, and a block is a rectangle of one slice
//! (addrlib gfx10, `HwlComputeCmaskAddrFromCoord` and `HwlComputeDccAddrFromCoord`: `xb = x / metaBlkWidth`, `yb = y / metaBlkHeight`,
//! `blkIndex = yb * pitchInBlock + xb`, `sliceSize * slice` bytes in; `metaclear::blocks_area`). The state each fill word means is the one the whole
//! fill uses (`metaclear::cmask_state`, `metaclear::dcc_code`): a clear to a value, or a state that leaves the colours as they are. The pixels of the
//! blocks a clearing piece holds are cleared as Vulkan clears a rectangle: `vkCmdClearAttachments` inside a dynamic rendering instance that loads and
//! stores the attachment ("clears all samples in the named rectangle"; the rest of the image is untouched). A piece that starts or ends inside a block, a
//! plane the registers cannot size, a state that has no value, or a fill that is no clear of this image is the named hole, whole, as before: nothing
//! is recorded unless every piece of the fill has its answer.
//!
//! Cost: nothing unless a fill is pending over a bound target's metadata and it is partial. Then one pass over the fill's pieces and blocks (at most
//! [`metaclear::AREA_RECT_CAP`] rectangles), and one rendering instance with the rectangles' clears for each array slice the fill reaches.

use super::*;
use crate::gpu::native_frame::issue::seam::graphics_scoped;
use super::target_spec::{COLOR_CLEAR_CHANGED, COLOR_CLEAR_QUEUE, MetaBind, target_fill_placement, MetaKind, TargetSpec, cmask_geometry_of, dcc_geometry_of, proven_clear_words};

/// One piece of a partial fill, decided.
pub(super) struct PartialPiece {
    fill: metaclear::MetaFill,
    /// The clear its blocks ask for, or None when the piece leaves the colours as they are.
    clear: Option<PartialClear>,
}

pub(super) struct PartialClear {
    value: vk::ClearColorValue,
    rects: Vec<metaclear::AreaRect>,
    /// The colour came from the clear registers (DCC code 0x20 or CMASK state 0x0).
    register: bool,
}

impl PartialPiece {
    #[cfg(test)]
    pub(super) fn rects(&self) -> Option<&[metaclear::AreaRect]> {
        self.clear.as_ref().map(|c| c.rects.as_slice())
    }
}

/// What every piece of a partial fill over `m`'s plane asks for (the pure half of [`NativeImages::partial_meta_clear`]): each piece's state and, for a
/// clearing piece, its colour and pixel rectangles. `words` are CB_COLORn_CLEAR_WORD0/1 when the registers prove them.
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_partial(pieces: &[metaclear::MetaFill], m: &MetaBind, geometry: &metaclear::MetaGeometry, t: &TargetSpec, words: Option<[u32; 2]>) -> Result<Vec<PartialPiece>, &'static str> {
    let mut plan = Vec::with_capacity(pieces.len());
    let mut total = 0usize;
    for &fill in pieces {
        let (code, comp_swap) = match m.kind {
            MetaKind::Cmask { comp_swap, samples, .. } => match metaclear::cmask_state(fill.word, samples)? {
                metaclear::CmaskState::ColorClearReg => (Some(metaclear::DccCode::Register), comp_swap),
                metaclear::CmaskState::Uncompressed { .. } => (None, comp_swap),
                // FMASK cleared to 0 with no clear of the colour: the samples are gathered from sample 0 (`meta_cmask_unchanged`, which takes the piece first), no clear.
                metaclear::CmaskState::Fmask0ColorExpanded => (None, comp_swap),
            },
            MetaKind::Dcc { comp_swap, shared, .. } => {
                if shared {
                    return Err(metaclear::name::DCC_SHARED_UNRESOLVED);
                }
                (Some(metaclear::dcc_code(fill.word)?), comp_swap)
            }
            MetaKind::Htile { .. } => return Err(metaclear::name::FILL_PARTIAL),
        };
        let Some(code) = code else {
            plan.push(PartialPiece { fill, clear: None });
            continue;
        };
        let value = metaclear::dcc_clear(code, t.format, comp_swap, words)?;
        let rects = metaclear::blocks_area(geometry, t.layers, t.width, t.height, fill.lo - m.base, fill.hi - m.base)?;
        total += rects.len();
        if total > metaclear::AREA_RECT_CAP {
            return Err(metaclear::name::FILL_PARTIAL);
        }
        plan.push(PartialPiece { fill, clear: Some(PartialClear { value, rects, register: code == metaclear::DccCode::Register }) });
    }
    Ok(plan)
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// A fill that holds part of a bound target's metadata (CMASK or DCC): the pixels of the blocks it holds are cleared, the states that leave the
    /// colours alone are taken as no change, and the caller takes the fill. `Err` names why the fill is no clear of this image (it is a hole, whole;
    /// nothing was recorded). See the module text.
    pub(super) fn partial_meta_clear(&mut self, io: &mut Io<'_>, regs: &Regs, slot: u32, t: &TargetSpec, m: MetaBind) -> Result<(), &'static str> {
        let (geometry, words) = match m.kind {
            MetaKind::Cmask { words, .. } => (cmask_geometry_of(regs, slot, t)?, words),
            MetaKind::Dcc { words, .. } => (dcc_geometry_of(regs, slot, t)?, words),
            MetaKind::Htile { .. } => return Err(metaclear::name::FILL_PARTIAL),
        };
        let size = m.size?;
        if geometry.slice_bytes().checked_mul(t.layers.max(1) as u64) != Some(size) {
            return Err(metaclear::name::EXTENT_UNPROVEN);
        }
        let (lo, hi) = (m.base, m.base.saturating_add(size));
        let pieces = self.refills.meta.runs(lo, hi);
        if pieces.is_empty() {
            return Ok(());
        }
        match self.active.surfaces.get(&t.base) {
            Some(e) if e.layers == t.layers && e.aspect.contains(vk::ImageAspectFlags::COLOR) => {}
            _ => return Err(metaclear::name::EXTENT_UNPROVEN),
        }
        let plan = plan_partial(&pieces, &m, &geometry, t, proven_clear_words(regs, slot, t.format, words))?;
        let word0 = 0x28C8C + 0x3C * slot;
        // The fill is a recorded guest buffer producer, as for the whole fill's clear: the recorder attaches its submission dependency before the clear.
        for piece in &plan {
            if piece.clear.is_some() {
                let source = target_fill_placement::<false>(io.arena, GuestRange { base: piece.fill.lo, len: piece.fill.hi - piece.fill.lo }, slot as u8, None)?;
                io.rec.buffer_use(source, Use::Read);
            }
        }
        // The views and the command first: nothing is changed unless every instance can be recorded.
        let mut views = Vec::new();
        let (image, aspect);
        {
            let e = self.active.surfaces.get_mut(&t.base).expect("held colour target");
            for piece in &plan {
                let Some(clear) = &piece.clear else { continue };
                let mut last = None;
                for r in &clear.rects {
                    if last == Some(r.layer) {
                        continue;
                    }
                    last = Some(r.layer);
                    let key = ViewKey { ty: vk::ImageViewType::TYPE_2D.as_raw(), format: e.format.as_raw(), aspect: vk::ImageAspectFlags::COLOR.as_raw(),
                        comps: [0; 4], levels: (0, 1), layers: (r.layer, 1), min_lod: 0, slices: (0, 0), purpose: Purpose::Color };
                    views.push((r.layer, Self::view_in(e, t.base, key)?));
                }
            }
            (image, aspect) = (e.image, e.aspect);
        }
        let (width, height) = {
            let e = &self.active.surfaces[&t.base];
            (e.width, e.height)
        };
        // A render pass and vkCmdClearAttachments need a pool that supports VK_QUEUE_GRAPHICS_BIT (VUID-vkCmdBeginRendering-commandBuffer-cmdpool,
        // VUID-vkCmdClearAttachments-commandBuffer-cmdpool): a graphics queue records them as before; a live compute queue records them in a graphics side
        // batch (`graphics_scoped`, one batch split per fill); where the device offers none, the named refusal (`color_attachment_clear_graphics_queue`).
        if !io.rec.graphics_work_offered() {
            return Err(COLOR_CLEAR_QUEUE);
        }
        graphics_scoped(&mut *io.rec, |rec| record_partial_clears(rec, image, aspect, (width, height), &plan, &views))?;
        // The ledger and the frame's text: each rectangle is written, each piece named.
        for piece in plan {
            let f = piece.fill;
            let Some(clear) = piece.clear else {
                self.fill_line(format!("meta fill #{} {:#x}+{:#x} word {:#010x}: target {:#x} {:?} unchanged (colours expanded)", f.index, f.lo, f.hi - f.lo, f.word, t.base, t.format));
                continue;
            };
            if D::WHAT_IF && let Some(mut log) = io.rec.writer_log().and_then(|w| w.recorded(None)) {
                let origin = writer_spans::buffer_origin(&mut log, f.lo, f.hi);
                if let Some(e) = self.active.surfaces.get(&t.base) {
                    for r in &clear.rects {
                        let mut write = writer_spans::ImageWrite::new(vk::ImageAspectFlags::COLOR, 0, (r.layer, 1), issue::allwhy::writer_log::Strength::Definite);
                        write.area = Some((r.x, r.y, r.x + r.w, r.y + r.h));
                        writer_spans::resident(&mut log, e, write, origin);
                    }
                }
            }
            for r in &clear.rects {
                ImageStore::mark_written_cover(self, t.base, 0, 0, (r.layer, 1), Must::Rect { rect: (r.x, r.y, r.x + r.w, r.y + r.h), extent: (width, height) });
            }
            if clear.register {
                self.active.register_clear_words.insert(t.base, [ctx_reg(regs, word0), ctx_reg(regs, word0 + 4)]);
            }
            let bits = unsafe { clear.value.uint32 };
            self.fill_line(format!("meta fill #{} {:#x}+{:#x} word {:#010x}: target {:#x} {:?} cleared to {bits:08x?} in {} rectangles of the blocks it holds",
                f.index, f.lo, f.hi - f.lo, f.word, t.base, t.format, clear.rects.len()));
        }
        Ok(())
    }
}

/// The partial fill's clears of `plan`, recorded inside the caller's `graphics_scoped` scope: `graphics_work` opens the side batch of a live compute queue
/// before the image is used (nothing of the fill was recorded before it). A graphics queue and a replay recorder: the same calls, in the same order.
/// Cost: one rendering instance and one `vkCmdClearAttachments` per layer run of each clearing piece; on a live compute queue one batch split for the fill.
pub(in crate::gpu::native_frame::images) fn record_partial_clears(rec: &mut dyn Recorder, image: vk::Image, aspect: vk::ImageAspectFlags, (width, height): (u32, u32), plan: &[PartialPiece], views: &[(u32, vk::ImageView)]) -> Result<(), &'static str> {
    let graphics = rec.graphics_work();
    rec.image_use(image, aspect, Use::Color);
    let cmd = rec.graphics_utility_cmd();
    if let Some(why) = rec.failed().or_else(|| (!graphics).then_some(COLOR_CLEAR_QUEUE)).or_else(|| (cmd == vk::CommandBuffer::null()).then_some(COLOR_CLEAR_CHANGED)) {
        return Err(why);
    }
    let d = &ctx().device;
    for piece in plan {
        let Some(clear) = &piece.clear else { continue };
        let mut at = 0;
        while at < clear.rects.len() {
            let layer = clear.rects[at].layer;
            let end = clear.rects[at..].iter().position(|r| r.layer != layer).map_or(clear.rects.len(), |n| at + n);
            let view = views.iter().find(|(l, _)| *l == layer).map(|(_, v)| *v).expect("a view was made for each layer");
            let attachment = [vk::RenderingAttachmentInfo::default().image_view(view).image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::LOAD).store_op(vk::AttachmentStoreOp::STORE)];
            let info = vk::RenderingInfo::default().render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width, height } })
                .layer_count(1).color_attachments(&attachment);
            let clear_attachment = [vk::ClearAttachment { aspect_mask: vk::ImageAspectFlags::COLOR, color_attachment: 0, clear_value: vk::ClearValue { color: clear.value } }];
            let rects: Vec<vk::ClearRect> = clear.rects[at..end].iter().map(|r| vk::ClearRect {
                rect: vk::Rect2D { offset: vk::Offset2D { x: r.x as i32, y: r.y as i32 }, extent: vk::Extent2D { width: r.w, height: r.h } },
                base_array_layer: 0, layer_count: 1 }).collect();
            // Vulkan Clear Commands: vkCmdClearAttachments clears all samples in the named rectangle; LOAD and STORE keep the rest of the image.
            unsafe {
                d.cmd_begin_rendering(cmd, &info);
                d.cmd_clear_attachments(cmd, &clear_attachment, &rects);
                d.cmd_end_rendering(cmd);
            }
            at = end;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use metaclear::{AreaRect, MetaFill, name};

    const BASE: u64 = 0x10_0000_0000;

    fn target(width: u32, height: u32, layers: u32, samples: u32, sw_mode: u32) -> TargetSpec {
        TargetSpec { base: 0x2000, format: vk::Format::R8G8B8A8_UNORM, width, height, layers, slice: 0, slice_count: 1, sw_mode, compressed: true,
            stencil: false, stencil_base: 0, stencil_tiled: false, stencil_sw_mode: 0, samples, mip: 0, levels: 1, form: super::target_spec::ColorForm::Plain }
    }

    fn cmask(size: u64, samples: u32) -> MetaBind {
        MetaBind { base: BASE, size: Ok(size), pipe_aligned: true, kind: MetaKind::Cmask { comp_swap: 0, words: [0x0403_0201, 0], samples } }
    }

    fn fill(lo: u64, hi: u64, word: u32) -> MetaFill {
        MetaFill { lo: BASE + lo, hi: BASE + hi, word, index: 0 }
    }

    /// covcb2m3: a partial CMASK fill, piece by piece: the clear registers' state clears the pixels of the blocks it holds (the colour is the registers'),
    /// the colours-expanded states change nothing, and every piece that has no answer (a code no source names, FMASK read as sample 0, tiles in different
    /// states, a piece that starts inside a block, no proven clear words) refuses the whole fill with its own name.
    #[test]
    fn covcb2m3_partial_cmask_fill_pieces() {
        let t = target(3840, 2160, 2, 4, 24);
        let g = metaclear::cmask_geometry(t.width, t.height, 24, true, 1, false).unwrap();
        let m = cmask(g.slice_bytes() * 2, 4);
        let words = Some([0x0403_0201, 0]);
        // Blocks 2..4 of slice 0 clear (the clear registers' word 0); blocks 6..8 are expanded; block 22 of the whole plane (slice 1, block 2) clears.
        let plan = plan_partial(&[fill(0x2000, 0x4000, 0), fill(0x6000, 0x8000, 0xEEEE_EEEE), fill(22 * 0x1000, 23 * 0x1000, 0)], &m, &g, &t, words).unwrap();
        assert_eq!(plan.len(), 3);
        assert_eq!(plan[0].rects(), Some(&[AreaRect { layer: 0, x: 2048, y: 0, w: 1792, h: 512 }][..]));
        assert_eq!(plan[1].rects(), None);
        assert_eq!(plan[2].rects(), Some(&[AreaRect { layer: 1, x: 2048, y: 0, w: 1024, h: 512 }][..]));
        let clear = plan[0].clear.as_ref().unwrap();
        assert!(clear.register);
        assert_eq!(unsafe { clear.value.float32 }, [1u32, 2, 3, 4].map(|v| v as f32 / 255.0), "the registers' bytes, as 8 bit unorm");
        let refused = |pieces: &[MetaFill], words| plan_partial(pieces, &m, &g, &t, words).err();
        // Every nibble other than the clear, the expanded codes and FMASK-zero is named; so is a word whose nibbles differ.
        assert!(plan_partial(&[fill(0, 0x1000, 0xCCCC_CCCC)], &m, &g, &t, words).unwrap()[0].clear.is_none(), "FMASK cleared to 0: a gather, no clear");
        assert_eq!(refused(&[fill(0, 0x1000, 0xDDDD_DDDD)], words), Some(name::CMASK_CODE_UNNAMED));
        assert_eq!(refused(&[fill(0, 0x1000, 0x4444_4444)], words), Some(name::CMASK_CODE_UNNAMED));
        assert_eq!(refused(&[fill(0, 0x1000, 0x0000_0001)], words), Some(name::CMASK_FMASK_FILL_UNMODELED));
        // A piece that starts or ends inside a block, or runs past the plane.
        assert_eq!(refused(&[fill(0x800, 0x1000, 0)], words), Some(name::FILL_PARTIAL));
        assert_eq!(refused(&[fill(0, 0x1800, 0)], words), Some(name::FILL_PARTIAL));
        assert_eq!(refused(&[fill(0x28000, 0x29000, 0)], words), Some(name::FILL_PARTIAL));
        // One good piece does not carry a bad one: nothing is recorded.
        assert_eq!(refused(&[fill(0, 0x1000, 0), fill(0x2000, 0x3000, 0xDDDD_DDDD)], words), Some(name::CMASK_CODE_UNNAMED));
        // The clear registers are not proven: the register clear has no value.
        assert_eq!(refused(&[fill(0, 0x1000, 0)], None), Some(name::CLEAR_WORD_UNPROVEN));
        // Colours expanded needs no words at all.
        assert!(plan_partial(&[fill(0, 0x1000, 0xEEEE_EEEE)], &m, &g, &t, None).is_ok());
    }

    /// covcb2m3: a partial DCC fill clears the pixels of its blocks with the code's value (the code table is the whole fill's: 0xFF uncompressed and a
    /// shared DCC keep their names).
    #[test]
    fn covcb2m3_partial_dcc_fill_pieces() {
        let t = target(1920, 1080, 1, 1, 27);
        let g = metaclear::dcc_geometry(t.width, t.height, 4, 27, true, 1, false).unwrap();
        let dcc = |shared| MetaBind { base: BASE, size: Ok(g.slice_bytes()), pipe_aligned: true, kind: MetaKind::Dcc { comp_swap: 0, words: [0, 0], shared } };
        let m = dcc(false);
        let word = |b: u8| u32::from_ne_bytes([b; 4]);
        let b = g.block_bytes;
        // The first block of the first row, cleared to 0000; the second to 1111.
        let plan = plan_partial(&[fill(0, b, word(0x00)), fill(b, 2 * b, word(0xC0))], &m, &g, &t, None).unwrap();
        let (w, h) = (g.block_w, g.block_h);
        assert_eq!(plan[0].rects(), Some(&[AreaRect { layer: 0, x: 0, y: 0, w, h }][..]));
        assert_eq!(plan[1].rects(), Some(&[AreaRect { layer: 0, x: w, y: 0, w, h }][..]));
        assert!(!plan[0].clear.as_ref().unwrap().register);
        assert_eq!(unsafe { plan[0].clear.as_ref().unwrap().value.float32 }, [0.0; 4]);
        assert_eq!(unsafe { plan[1].clear.as_ref().unwrap().value.float32 }, [1.0; 4]);
        assert_eq!(plan_partial(&[fill(0, b, word(0xFF))], &m, &g, &t, None).err(), Some(name::DCC_UNCOMPRESSED));
        assert_eq!(plan_partial(&[fill(0, b, word(0x10))], &m, &g, &t, None).err(), Some(name::DCC_COMP_TO_SINGLE));
        assert_eq!(plan_partial(&[fill(0, b, word(0x33))], &m, &g, &t, None).err(), Some(name::DCC_CODE_UNKNOWN));
        assert_eq!(plan_partial(&[fill(0, b, 0)], &dcc(true), &g, &t, None).err(), Some(name::DCC_SHARED_UNRESOLVED));
        assert_eq!(plan_partial(&[fill(0, b / 2, 0)], &m, &g, &t, None).err(), Some(name::FILL_PARTIAL));
        // The register clear code with proven words is the registers' colour.
        let plan = plan_partial(&[fill(0, b, word(0x20))], &m, &g, &t, Some([0x0403_0201, 0])).unwrap();
        assert!(plan[0].clear.as_ref().unwrap().register);
    }
}
