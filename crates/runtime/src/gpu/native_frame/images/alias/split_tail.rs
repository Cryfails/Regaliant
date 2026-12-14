//! ALIAS-14 f, the split cell: a cell of a parked image that the held image's range meets in part (pm11ni first q48#92: layer 1 of the four-layer
//! 1024x1024 D32 array at 0x10c97b0000, whose first 0x380000 bytes the 1280x720 RGBA16F image's 0x780000 bytes hold). After the held image's
//! write-back (`reshape_sync_for`) the arena holds the newest bytes of the part inside the held range; the newest bytes of the rest are the parked
//! image's own, which the arena never got. A refill of the whole cell from the arena would take those stale, and a refill of part of a cell is no
//! Vulkan copy (`vkCmdCopyBufferToImage` writes whole texel rectangles; the guest bytes of part of a tiled layer are not one). So the PC way is the
//! memory's own order: the parked image's bytes outside the held range are written back to the arena (its layer copied to a staging buffer by
//! `vkCmdCopyImageToBuffer` and scattered into the guest layout by the tile kernel inside those parts only, `Layout::device_words` with the part's
//! window: no byte of the held range is written), and the restore then owes the cell the arena's bytes whole (`owe_held_tail`: the detile kernel
//! and the buffer-to-image copy of the refill). The cell then holds the held image's bytes and the parked image's, each from its proven home.
//!
//! The write-back is made only of the image `parked_tail` passed (not stale, incomplete, holed, compressed, multisampled or a volume, no refused
//! row, no other home this frame, no shadowing write of any frame outside the held range: `Contents::parked_shadow`), of a plane the guest layout
//! describes (`guest_plane`) with no conversion the device cannot make. Any refusal names its reason and the cell stays unproven. A level a
//! writer fetched for writing (`Rows::attempted`) that no recorded row of the image proves did not run here: its bytes are in neither the image
//! nor the arena, so the cell is refused as the layer sync refuses such a level (`texture_view_unfilled`), never given as the arena's. A cell
//! whose recorded proof was taken (`Rows::dropped`) is refused as unproven the same way.
//! A live store notes each outcome (`parked_tail_sync`, at most 16 lines): `recorded` is commands recorded into the batch, not GPU completion.
//! Cost: nothing without a split cell; else one image-to-buffer copy a split cell and one tile dispatch a part (about 2 times the part's bytes of
//! GPU work), then the refill of the cell.

use ash::vk::Handle as _;
use crate::gpu::native_frame::images::*;
use crate::gpu::native_frame::images::guestsync::{geometry, guest_plane};
use crate::gpu::native_frame::images::depth_formats::{self, DepthConv};
use crate::gpu::native_frame::images::{depthcopy, stagingpool};
use crate::gpu::native_frame::{gpudetile, gpuword};

/// The split cells `split` of the parked image `e` outside the held range `[hlo, hhi)`: per cell, the layer-relative windows `[lo, hi)` its own
/// bytes are in. None: a cell with no span, or one before its layer's first byte. Pure.
pub(in crate::gpu::native_frame::images) fn tail_parts(e: &Entry, (hlo, hhi): (u64, u64), split: &BTreeSet<(u32, u32)>) -> Option<Vec<((u32, u32), Vec<(u64, u64)>)>> {
    let (lo, ss, _) = geometry(e)?;
    let mut out = Vec::new();
    for &(l, y) in split {
        let (a, b) = e.cell_span(l, y)?;
        let start = lo.checked_add(u64::from(y).checked_mul(ss)?)?;
        if a < start {
            return None;
        }
        let parts = [(a, b.min(hlo)), (a.max(hhi), b)].into_iter().filter(|&(p, q)| p < q).map(|(p, q)| (p - start, q - start)).collect();
        out.push(((l, y), parts));
    }
    Some(out)
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// Writes the bytes of the parked image `index` of `base` in `parts` (`tail_parts`) back to the arena and returns the cells whose bytes the
    /// arena then holds whole. An image that holds nothing of its own (made from the arena's bytes and never written: no recorded row, not made by
    /// a command of an earlier frame, no save texels) holds the arena's bytes already, and its cells are given with nothing recorded, as the layer
    /// sync gives such a layer (`layer_verdict_with`: the arena's). Err: the reason no byte was written. Cost: see the module.
    pub(in crate::gpu::native_frame::images) fn sync_parked_tail(&mut self, io: &mut Io<'_>, base: u64, index: usize, parts: &[((u32, u32), Vec<(u64, u64)>)]) -> Result<BTreeSet<(u32, u32)>, &'static str> {
        let image = self.contents.parked.get(&base).and_then(|v| v.get(index)).map_or(0, |p| p.e.image.as_raw());
        let done = depthcopy::scoped(io, |io| self.sync_parked_tail_in(io, base, index, parts));
        self.trace_parked_tail(base, image, parts, &done);
        done.map(|(cells, _)| cells)
    }

    /// The live note of one tail write-back: the cells, the bytes the copy staged (0: nothing recorded, the arena held the image's bytes) or
    /// the refusal. Recording is not completion: the batch's timeline says when the GPU ran it. Cost: one atomic load past the cap.
    #[cold]
    fn trace_parked_tail(&self, base: u64, image: u64, parts: &[((u32, u32), Vec<(u64, u64)>)], done: &Result<(BTreeSet<(u32, u32)>, u64), &'static str>) {
        use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
        static SEEN: AtomicUsize = AtomicUsize::new(0);
        if !self.retirement.live_retire || SEEN.load(Relaxed) >= 16 || SEEN.fetch_add(1, Relaxed) >= 16 {
            return;
        }
        let outcome = match done {
            Ok((cells, 0)) => format!("arena_holds cells={cells:?}"),
            Ok((cells, staged)) => format!("recorded cells={cells:?} staged_bytes={staged:#x}"),
            Err(why) => format!("refused why={why}"),
        };
        crate::info!("NFRAME LIVE parked_tail_sync cmd={} base={base:#x} image={image:#x} windows={parts:x?} {outcome}",
            crate::gpu::native_frame::compute::cmd_name(self.contents.ledger.cmd));
    }

    /// G487 carry (unit N2c): the layers of the multisampled parked image `index` of `base` read out into the arena by the tree's own sample route
    /// (`msaamove::msaa_load_layers`: per part and sample one fused dispatch of a storage view, a fetch of the attachment route, or a depth plane through
    /// a scratch). That route reads the image held at `base`, so for the call the parked image is the held one (the two entries are swapped in the store's
    /// table and swapped back after, the entries untouched otherwise, the surface index not rebuilt since no range changes). The guest layers are declared written
    /// before the kernels write them. Err: the route's own refusal (no storage view, no graphics queue for a depth copy, no kernel), by its name; the memory
    /// then stays as it is. Cost: per layer and sample one dispatch (a depth plane adds one copy of the layer); nothing is staged.
    fn parked_msaa_load(&mut self, io: &mut Io<'_>, base: u64, index: usize, layers: &[(BufRef, u32, Vec<[u32; 28]>)]) -> Result<(), &'static str> {
        let c = self.device();
        let mut items = Vec::new();
        for (dst, y, words) in layers {
            io.rec.buffer_use(*dst, Use::Write);
            items.push(crate::gpu::native_frame::images::msaamove::LoadItem { layer: *y, dst: c.buffer_address(dst.buffer).wrapping_add(dst.offset), words: words.clone() });
        }
        let swapped = match (self.active.surfaces.get_mut(&base), self.contents.parked.get_mut(&base).and_then(|list| list.get_mut(index))) {
            (Some(held), Some(parked)) => {
                std::mem::swap(held, &mut parked.e);
                true
            }
            _ => false,
        };
        if !swapped {
            return Err(name::SURFACE_ALIAS);
        }
        let result = self.msaa_load_layers(io, base, &items);
        if let (Some(held), Some(parked)) = (self.active.surfaces.get_mut(&base), self.contents.parked.get_mut(&base).and_then(|list| list.get_mut(index))) {
            std::mem::swap(held, &mut parked.e);
        }
        result
    }

    fn sync_parked_tail_in(&mut self, io: &mut Io<'_>, base: u64, index: usize, parts: &[((u32, u32), Vec<(u64, u64)>)]) -> Result<(BTreeSet<(u32, u32)>, u64), &'static str> {
        let p = self.contents.parked.get(&base).and_then(|v| v.get(index)).ok_or(name::SURFACE_ALIAS)?;
        let e = &p.e;
        let (lo, ss, layers) = geometry(e).ok_or(name::IMAGE_GUEST_LAYOUT_UNKNOWN)?;
        let Ok(layout) = &e.layout else { return Err(name::IMAGE_GUEST_LAYOUT_UNKNOWN) };
        let Some((plane, plane_bytes)) = guest_plane(e) else { return Err(name::IMAGE_GUEST_DEPTH_UNSERVED) };
        if u64::from(plane_bytes) != 1u64 << layout.elem_log2 {
            return Err(name::IMAGE_GUEST_FORMAT);
        }
        // One-sample, one-slice layers only: the copy and the kernel's words below are of a plain 2D layer. Unit N2c, G487 carry: a multisampled image is
        // written back by the tree's own sample route (`msaamove::msaa_load_layers`, one fused dispatch per part and sample, the image made the held one for
        // the call), a volume by one copy of each level's whole depth (`Layout::thick`, `mip_depth`, as the layer sync does); strict keeps the refusal.
        let multi = e.samples != 1 || layout.msaa.is_some();
        if (multi || e.volume || layout.thick.is_some()) && !self.carrying() {
            return Err(name::IMAGE_GPU_WRITTEN_RANGE);
        }
        if multi && (layout.msaa.is_none() || e.samples == 1) {
            return Err(name::IMAGE_MSAA_STORAGE);
        }
        let (image, aspect) = (e.image, e.aspect);
        let conv = e.depth_layout.map_or(DepthConv::Exact, |d| d.conv);
        if let Some(why) = depth_formats::transfer_refusal(conv, true) {
            return Err(why);
        }
        let own = e.native_made || e.saved_gpu || !p.rows.recorded.is_empty();
        // A level a writer fetched for writing with no recorded row of it: that writer did not run here (see the module).
        let unrun = |l: u32| p.rows.attempted.iter().any(|&(_, a)| a == l) && !p.rows.recorded.iter().any(|&(_, r, _)| r == l);
        let mut given = BTreeSet::new();
        let mut work = Vec::new();
        // The layers of a multisampled image: where the guest layer is, the layer and the words of each part and sample (`msaamove::LoadItem` once placed).
        let mut msaa_layers: Vec<(BufRef, u32, Vec<[u32; 28]>)> = Vec::new();
        let mut staged = 0u64;
        for &((l, y), ref windows) in parts {
            if y >= layers || l >= e.levels {
                return Err(name::IMAGE_GPU_WRITTEN_RANGE);
            }
            if unrun(l) {
                return Err(name::TEXTURE_VIEW_UNFILLED);
            }
            // A cell whose recorded proof a write through another alias took holds bytes nothing proves: neither staged nor given as the arena's.
            if p.rows.dropped.iter().any(|&(_, dl, dy)| (dl, dy) == (l, y)) {
                return Err(hole::IMAGE_CONTENTS_UNPROVEN);
            }
            given.insert((l, y));
            if !own || windows.is_empty() {
                continue;
            }
            if plane == vk::ImageAspectFlags::DEPTH {
                e.checked_plane(DsPlane::Depth, e.image, (0, e.levels), (y, 1))?;
            }
            let m = layout.mips.get(l as usize).ok_or(name::IMAGE_GPU_WRITTEN_RANGE)?;
            let layer = GuestRange { base: lo + u64::from(y) * ss, len: ss };
            for &(a, b) in windows {
                if b > ss || io.arena.non_resident(GuestRange { base: layer.base + a, len: b - a }) {
                    return Err(name::IMAGE_GPU_WRITTEN_NONRESIDENT);
                }
            }
            let dst = io.arena.locate(layer).map_err(|_| name::IMAGE_GPU_WRITTEN_RANGE)?;
            if let Some(ms) = layout.msaa.as_deref() {
                // A multisampled layer has one level; its words are the part-major, sample-minor words of the fused kernel (`plane_words_all`).
                if l != 0 {
                    return Err(name::IMAGE_GPU_WRITTEN_RANGE);
                }
                let words: Vec<[u32; 28]> = windows.iter().map(|&(a, b)| ms.plane_words_all(y, a, b).ok_or(name::IMAGE_GPU_WRITTEN_RANGE)).collect::<Result<_, _>>()?;
                msaa_layers.push((dst, y, words));
                continue;
            }
            let words: Vec<[u32; 28]> = windows.iter().map(|&(a, b)| layout.device_words(l as usize, y, a, b).ok_or(name::IMAGE_GPU_WRITTEN_RANGE)).collect::<Result<_, _>>()?;
            let depth = layout.thick.as_ref().map_or(1, |t| t.mip_depth.get(l as usize).copied().unwrap_or(1));
            let region = Region { mip: l, layer: y, buffer_offset: staged, width: m.texel_w, height: m.texel_h, depth };
            // (A held 16-bit depth has the held texels first, the guest's texels after them: `depth_formats::guest_offset`.)
            staged += depth_formats::extra_bytes(conv, &region) + gpudetile::slot_bytes(words[0][7]);
            work.push((region, dst, words));
        }
        if !msaa_layers.is_empty() {
            self.parked_msaa_load(io, base, index, &msaa_layers)?;
        }
        if work.is_empty() {
            return Ok((given, 0));
        }
        if !gpudetile::tile_available() {
            return Err(name::IMAGE_GPU_DETILE_UNAVAILABLE);
        }
        // A depth plane read into the staging buffer is graphics-only work (VUID-vkCmdCopyImageToBuffer-commandBuffer-10216): asked before anything is recorded.
        let plane_copy = depthcopy::is_plane(plane);
        if plane_copy {
            depthcopy::gate(&*io.rec)?;
        }
        let c = self.device();
        let pooled = stagingpool::take(c, staged).map_err(|why| {
            crate::warn!("native images: parked tail staging {staged} bytes: {why}");
            name::IMAGE_UPLOAD
        })?;
        let (staging, addr) = (pooled.buffer, pooled.addr);
        self.hold_pooled(crate::gpu::native_frame::memstat::Kind::Upload, pooled);
        if plane_copy {
            depthcopy::open(&mut *io.rec)?;
        }
        // The image's earlier writes are made visible to the copy, and the arena's layer ranges are declared written before the kernel writes them
        // (earlier readers and writers of the memory are ordered before it, the refill's read after it).
        io.rec.image_use(image, aspect, Use::TransferSrc);
        for (_, dst, _) in &work {
            io.rec.buffer_use(*dst, Use::Write);
        }
        let regions: Vec<vk::BufferImageCopy> = work.iter().map(|(r, _, _)| {
            vk::BufferImageCopy::default()
                .buffer_offset(r.buffer_offset)
                .image_subresource(vk::ImageSubresourceLayers { aspect_mask: plane, mip_level: r.mip, base_array_layer: r.layer, layer_count: 1 })
                .image_extent(vk::Extent3D { width: r.width, height: r.height, depth: r.depth })
        }).collect();
        unsafe { c.device.cmd_copy_image_to_buffer(io.rec.cmd(), image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, staging, &regions) };
        let held: Vec<Region> = work.iter().map(|(r, _, _)| *r).collect();
        gpuword::record(io.rec.cmd(), &depth_formats::word_jobs(conv, depth_formats::Way::ToGuest, addr, &held))?;
        let mut jobs = Vec::new();
        for (r, dst, words) in &work {
            let to = c.buffer_address(dst.buffer).wrapping_add(dst.offset);
            for w in words {
                jobs.push(gpudetile::Job { src: addr + depth_formats::guest_offset(conv, r), dst: to, words: *w });
            }
        }
        gpudetile::record_tile(io.rec.cmd(), &jobs)?;
        Ok((given, staged))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::detile::{GAME_PIPES, SurfaceDesc};
    use crate::gpu::native_frame::images::ledger::alias::tests::entry;
    use crate::gpu::native_frame::issue::seam::fakes::{HoleList, NoteRecorder, OneRun};

    const A: u64 = 0x1000_0000;

    /// pm11si first q48#92 in small: a four-layer D32 array parked at `A` that nothing recorded a write of, and the split cell (0, 1) of a held
    /// range ending half way into layer 1. Returns the store, the parts past the held range and the layer stride.
    fn parked(attempted: bool) -> (NativeImages, Vec<((u32, u32), Vec<(u64, u64)>)>, u64) {
        let layout = NativeLayout::new_evidence(&SurfaceDesc { sw_mode: 27, format: 56, width: 512, height: 512, levels: 1, slices: 4, linear_pitch: None }, GAME_PIPES).expect("layout");
        let mut e = entry(A, layout, 1, 4, Made::Depth);
        e.format = vk::Format::D32_SFLOAT;
        e.aspect = vk::ImageAspectFlags::DEPTH;
        let ss = e.slice.expect("stride");
        let parts = tail_parts(&e, (A, A + ss + ss / 2), &[(0, 1)].into()).expect("parts");
        assert_eq!(parts, vec![((0, 1), vec![(ss / 2, ss)])], "only the bytes past the held range, layer-relative");
        let mut s = NativeImages::new();
        let mut rows = Rows::default();
        if attempted {
            rows.attempted.push((A, 0));
        }
        s.contents.parked.entry(A).or_default().push(Parked { e, rows, shadowed: true });
        (s, parts, ss)
    }

    fn run(s: &mut NativeImages, parts: &[((u32, u32), Vec<(u64, u64)>)], ss: u64) -> Result<BTreeSet<(u32, u32)>, &'static str> {
        let arena = OneRun { base: A, bytes: vec![0; (4 * ss) as usize], save_holes: Vec::new() };
        let (mut rec, mut holes) = (NoteRecorder::default(), HoleList::default());
        let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
        let done = s.sync_parked_tail(&mut io, A, 0, parts);
        s.contents.parked.clear();
        done
    }

    /// The positive case: an image no writer touched holds the arena's bytes past the held range, so the split cell is given whole with
    /// nothing recorded (the restore's refill then reads both homes from the arena).
    #[test]
    fn an_unwritten_parked_tail_is_the_arenas_bytes() {
        let (mut s, parts, ss) = parked(false);
        assert_eq!(run(&mut s, &parts, ss), Ok([(0, 1)].into()));
    }

    /// The negative control: a writer fetched the level for writing and no recorded row proves it ran. Its bytes are in neither the image nor
    /// the arena, so the cell is refused by the layer sync's name, not given as the arena's.
    #[test]
    fn a_parked_tail_an_unrun_writer_reached_is_refused() {
        let (mut s, parts, ss) = parked(true);
        assert_eq!(run(&mut s, &parts, ss), Err(name::TEXTURE_VIEW_UNFILLED));
    }

    /// A split cell whose recorded proof was dropped (no recorded row left, so the image would read as holding nothing of its own) is refused
    /// as unproven, not given as the arena's; a dropped row of another layer leaves the split cell given.
    #[test]
    fn a_parked_tail_whose_proof_was_dropped_is_refused() {
        let (mut s, parts, ss) = parked(false);
        s.contents.parked.get_mut(&A).expect("parked")[0].rows.dropped.push((A, 0, 3));
        assert_eq!(run(&mut s, &parts, ss), Ok([(0, 1)].into()), "another layer's dropped proof");
        let (mut s, parts, ss) = parked(false);
        s.contents.parked.get_mut(&A).expect("parked")[0].rows.dropped.push((A, 0, 1));
        assert_eq!(run(&mut s, &parts, ss), Err(hole::IMAGE_CONTENTS_UNPROVEN));
    }
}
