//! The refill of a multisampled colour image from the arena (ALIAS-12, fixm6alias3m): the PC way of "a write through another surface
//! changed the bytes this image covers".
//!
//! Vulkan, `vkCmdCopyBufferToImage`: the image must have a sample count of `VK_SAMPLE_COUNT_1_BIT`, so a multisampled image is never the
//! target of the copy the one-sample refill records. The engine's own multisample store kernel (`rdna::kernels::msaa_image_store`:
//! `OpImageWrite` with the `Sample` operand on the image's storage view) puts each fragment plane in the image, the route an image made over
//! written memory takes its first contents by (`create.rs` `device_layers_msaa`, `msaaimg::msaa_store_layers`). The sample count of either
//! side of a shared span therefore only decides which kernel moves the bytes: a refill of the cell is one `gpudetile` dispatch per
//! (fragment plane, layer) into a device staging (`MsaaLayout::plane_words`: the sample and the slice are the detile kernel's one constant) or,
//! over bytes the CPU holds, one CPU detile of the layer (`detile_slice_msaa`), then one store dispatch per layer. Bytes are moved, never
//! converted, and nothing is decompressed (a multisampled colour slot with CMASK or FMASK is refused before it is ever held,
//! `TARGET_CMASK_FMASK_UNMODELED`, and DCC or HTILE is `compressed()`).
//!
//! Device facts as offered: the image was made with a storage use only where the device lists the sample count with it (VUID-VkImageCreateInfo-
//! usage-00968: a storage image of more than one sample needs `shaderStorageImageMultisample`; `Entry::msaa_storage`), and the kernels were
//! made (`TransferCaps::msaa_kernels`). Without either the refill stays `image_msaa_copy_unserved` (`refill_plan_with`, the same name and
//! order as before). A depth image has no storage format (`msaaimg`): `image_msaa_depth_contents_unserved`, whose native answer is
//! `depth_restore`'s per-sample attachment route, a separate piece. The sample-rate colour pass a device without the storage feature could use
//! (Vulkan, sample shading) is not built here: it is a different mechanism, named.
//!
//! Cost per served cell (a whole layer, level 0): about 4 times the layer's bytes on the GPU (the plane detile reads and writes the layer,
//! the store reads the planes and writes the image) in two dispatch lists and the barrier pairs of `gpudetile::record` and `msaaimg::record`;
//! once at the first use of an owed cell, nothing per draw. The CPU route adds one detile of the layer per cell.

use super::*;
use crate::gpu::native_frame::images::*;

impl<D: ImageDiagnostics> NativeImages<D> {
    /// Records the sources of the plan's cells of the multisampled colour image at `base` and stores them in the image: returns the bytes staged.
    /// Nothing is recorded before every cell's source is known to be readable (a refusal leaves no half-served image). Cost: see the module text.
    pub(super) fn refill_msaa_sources(&mut self, io: &mut Io<'_>, base: u64, plan: &Plan) -> Result<u64, &'static str> {
        if !msaaimg::available() {
            return Err(name::IMAGE_MSAA_STORAGE);
        }
        // The device sources (a layer's arena range, its buffer, the words of each fragment plane) and the CPU detile of the others.
        let mut device: Vec<(u32, BufRef, Vec<[u32; 28]>)> = Vec::new();
        let (mut staging, mut cpu_regions): (Vec<u8>, Vec<Region>) = (Vec::new(), Vec::new());
        let (plane, stride) = {
            let Some(e) = self.active.surfaces.get(&base) else { return Ok(0) };
            let Ok(layout) = &e.layout else { return Err(name::IMAGE_MEMORY_WRITE_NOT_APPLIED) };
            let Some(ms) = layout.msaa.as_deref() else { return Err(name::IMAGE_MSAA_STORAGE) };
            let Some((lo, _)) = e.range else { return Err(name::IMAGE_MEMORY_WRITE_NOT_APPLIED) };
            for c in &plan.cells {
                // The whole layer of the one level: a multisampled image has no mips and its cell is the layer's every fragment plane.
                let view = ViewFill { lo: 0, hi: layout.slice_size, base_level: 0, last_level: 0 };
                let abs = GuestRange { base: lo + u64::from(c.layer) * layout.slice_size, len: layout.slice_size };
                let region = || ImageRegion { base, image: e.image, aspect: e.aspect.as_raw(), levels: (c.level, 1), layers: (c.layer, 1), rect: None, samples: None };
                if c.level != 0 || c.window != (0, layout.slice_size) {
                    self.contents.ledger.diagnostics.record(|out| out.image_finding(ImageStage::RefillSource, Some(region()), ImageResult::Failed(name::IMAGE_MEMORY_WRITE_NOT_APPLIED)));
                    return Err(name::IMAGE_MEMORY_WRITE_NOT_APPLIED);
                }
                if io.arena.gpu_written(abs) {
                    let source = msaa_device_source(io.arena, ms, abs, c.layer);
                    self.contents.ledger.diagnostics.record(|out| {
                        if let Err(why) = source.as_ref() {
                            out.image_finding(ImageStage::RefillSource, Some(region()), ImageResult::Failed(why));
                        }
                    });
                    let (src, words) = source?;
                    device.push((c.layer, src, words));
                } else {
                    let mut names = BTreeSet::new();
                    let done = upload_layers_from(c.layer, base, c.layer + 1, layout, Some(&view), io.arena, &mut names, &mut staging, &mut cpu_regions);
                    if !done.contains(&c.layer) {
                        self.contents.ledger.diagnostics.record(|out| {
                            out.image_finding(ImageStage::RefillSource, Some(region()), ImageResult::Failed(name::IMAGE_MEMORY_WRITE_NOT_APPLIED));
                        });
                        for n in names {
                            io.holes.hole(Hole { name: n, addr: base, at: None, area: None, detail: None, span: None });
                        }
                        return Err(name::IMAGE_MEMORY_WRITE_NOT_APPLIED);
                    }
                }
            }
            let plane = msaaimg::plane_stride(ms.width, ms.height, ms.elem_log2);
            (plane, plane * u64::from(ms.frags))
        };
        let c = ctx();
        let mut fills: Vec<msaaimg::Fill> = Vec::new();
        let mut bytes = 0u64;
        if !device.is_empty() {
            // One device staging, the layers' fragment planes `plane_stride` apart (the creation route's sequence).
            let total = stride * device.len() as u64;
            let staged = c.device_buffer_addressed(total, vk::BufferUsageFlags::STORAGE_BUFFER).map_err(|e| {
                crate::warn!("native images: refill staging {total} bytes: {e}");
                name::IMAGE_UPLOAD
            });
            self.observe_image_result(ImageStage::RefillStaging, &staged, || None);
            let (buffer, memory, addr) = staged?;
            self.hold(super::super::memstat::Kind::Upload, buffer, memory, total);
            let mut jobs = Vec::new();
            for (i, (layer, src, words)) in device.iter().enumerate() {
                io.rec.buffer_use(*src, Use::Read);
                let from = c.buffer_address(src.buffer).wrapping_add(src.offset);
                let at = addr + i as u64 * stride;
                for (s, w) in words.iter().enumerate() {
                    jobs.push(super::super::gpudetile::Job { src: from, dst: at + s as u64 * plane, words: *w });
                }
                fills.push(msaaimg::Fill { layer: *layer, addr: at });
            }
            let recorded = super::super::gpudetile::record(io.rec.cmd(), &jobs);
            self.observe_image_result(ImageStage::RefillDetile, &recorded, || None);
            recorded?;
            bytes += total;
        }
        if !cpu_regions.is_empty() {
            let addr = self.msaa_stage(&staging)?;
            fills.extend(msaaimg::fills_of(&cpu_regions, addr));
            bytes += staging.len() as u64;
        }
        self.msaa_store_layers(io, base, &fills)?;
        Ok(bytes)
    }
}

/// Where a whole layer of a multisampled surface lies on the device and the detile words of each of its fragment planes
/// (`MsaaLayout::plane_words`): the layer's arena range is resident, mapped in one buffer, and 4-byte aligned (the kernel loads dwords).
fn msaa_device_source(arena: &dyn Arena, ms: &detile::MsaaLayout, range: GuestRange, layer: u32) -> Result<(BufRef, Vec<[u32; 28]>), &'static str> {
    if !super::super::gpudetile::available() {
        return Err(name::IMAGE_GPU_DETILE_UNAVAILABLE);
    }
    if arena.non_resident(range) {
        return Err(name::IMAGE_GPU_WRITTEN_NONRESIDENT);
    }
    let src = arena.locate(range).map_err(|_| name::IMAGE_GPU_WRITTEN_RANGE)?;
    let words: Option<Vec<[u32; 28]>> = (0..ms.frags).map(|s| ms.plane_words(s, layer, 0, range.len)).collect();
    match words {
        Some(words) if src.offset % 4 == 0 => Ok((src, words)),
        _ => Err(name::IMAGE_GPU_WRITTEN_RANGE),
    }
}
