//! The refill of a multisampled colour image from the arena (ALIAS-12, fixm6alias3m and fixm6alias4m): the PC way of "a write through another surface
//! changed the bytes this image covers".
//!
//! Vulkan, `vkCmdCopyBufferToImage`: the image must have a sample count of `VK_SAMPLE_COUNT_1_BIT`, so a multisampled image is never the
//! target of the copy the one-sample refill records. The engine's own multisample kernels put the bytes in the image: `OpImageWrite` with the
//! `Sample` operand on the image's storage view, the route an image made over written memory takes its first contents by (`create.rs`
//! `device_layers_msaa`, `msaaimg::msaa_store_layers`). The sample count of either side of a shared span therefore only decides which kernel moves
//! the bytes. Bytes are moved, never converted, and nothing is decompressed (a multisampled colour slot with CMASK or FMASK is refused before it is
//! ever held, `TARGET_CMASK_FMASK_UNMODELED`, and DCC or HTILE is `compressed()`).
//!
//! Over bytes the GPU wrote (device-local guest memory) one fused dispatch per (cell, sample) reads the guest's swizzled bytes in place and writes the
//! sample (`rdna::kernels::msaa_guest_store`, fixm6alias4m, ALIAS-12K): the bytes cross the memory bus once, where the plane detile and the store of
//! fixm6alias3m moved them four times and staged a plane buffer. Over bytes the CPU holds the layer is detiled into fragment planes on the CPU
//! (`detile_slice_msaa`, one detile of the layer per cell) and one `msaa_image_store` dispatch per layer writes them.
//!
//! The cell is the window `[lo, hi)` of the layer's one level the ledger owes (ALIAS-12W): the one-sample refill's maths (`refill.rs`, `device_layer`:
//! the source is the arena's range of the window, `(src offset - lo)` a multiple of 4 so the kernel's dword loads line up, bytes of the layer outside
//! the window read as zero, as the CPU detile reads only the interval). A level other than 0 is a named refusal that cannot be reached: Vulkan
//! VUID-VkImageCreateInfo-samples-02257 asks `mipLevels` equal to 1 for an image of more than one sample, and a cell of a multisampled image is that level.
//!
//! Device facts as offered: the image was made with a storage use only where the device lists the sample count with it (VUID-VkImageCreateInfo-
//! usage-00968: a storage image of more than one sample needs `shaderStorageImageMultisample`; `Entry::msaa_storage`), and the kernels were
//! made (`TransferCaps::msaa_kernels`). Without either the refill stays `image_msaa_copy_unserved` (`refill_plan_with`, the same name and
//! order as before).
//!
//! Cost per served cell: one dispatch of `ceil(w / 8) * ceil(h / 8)` groups per sample and the barrier pair of `msaaimg::record_guest`, no staging
//! allocation; once at the first use of an owed cell, nothing per draw. The CPU route adds one detile of the layer per cell.

use super::*;
use crate::gpu::native_frame::images::*;

impl<D: ImageDiagnostics> NativeImages<D> {
    /// Records the sources of the plan's cells of the multisampled colour image at `base` and stores them in the image: returns the bytes staged.
    /// Nothing is recorded before every cell's source is known to be readable (a refusal leaves no half-served image). Cost: see the module text.
    pub(super) fn refill_msaa_sources(&mut self, io: &mut Io<'_>, base: u64, plan: &Plan) -> Result<u64, &'static str> {
        if !msaaroute::contents_kernels() {
            return Err(name::IMAGE_MSAA_STORAGE);
        }
        // The device sources (a window's arena range and the layer's byte 0 on the device) and the CPU detile of the others.
        let mut device: Vec<(u32, BufRef, (u64, u64))> = Vec::new();
        let (mut staging, mut cpu_regions): (Vec<u8>, Vec<Region>) = (Vec::new(), Vec::new());
        {
            let Some(e) = self.active.surfaces.get(&base) else { return Ok(0) };
            let Ok(layout) = &e.layout else { return Err(name::IMAGE_MEMORY_WRITE_NOT_APPLIED) };
            let Some(ms) = layout.msaa.as_deref() else { return Err(name::IMAGE_MSAA_STORAGE) };
            let Some((lo, _)) = e.range else { return Err(name::IMAGE_MEMORY_WRITE_NOT_APPLIED) };
            for c in &plan.cells {
                let region = || ImageRegion { base, image: e.image, aspect: e.aspect.as_raw(), levels: (c.level, 1), layers: (c.layer, 1), rect: None, samples: None };
                if let Err(why) = msaa_window(c, layout.slice_size) {
                    self.contents.ledger.diagnostics.record(|out| out.image_finding(ImageStage::RefillSource, Some(region()), ImageResult::Failed(why)));
                    return Err(why);
                }
                let view = ViewFill { lo: c.window.0, hi: c.window.1, base_level: 0, last_level: 0 };
                let abs = GuestRange { base: lo + u64::from(c.layer) * layout.slice_size + c.window.0, len: c.window.1 - c.window.0 };
                if io.arena.gpu_written(abs) {
                    let source = msaa_device_source(io.arena, ms, abs, c.layer, c.window);
                    self.contents.ledger.diagnostics.record(|out| {
                        if let Err(why) = source.as_ref() {
                            out.image_finding(ImageStage::RefillSource, Some(region()), ImageResult::Failed(why));
                        }
                    });
                    device.push((c.layer, source?, c.window));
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
        }
        let c = ctx();
        let mut fills: Vec<msaaimg::Fill> = Vec::new();
        let mut bytes = 0u64;
        for (layer, src, (wlo, whi)) in &device {
            io.rec.buffer_use(*src, Use::Read);
            // The address of the layer's byte 0: the window starts `wlo` bytes after it (a multiple of 4 apart from the buffer offset, `msaa_device_source`).
            let layer0 = c.buffer_address(src.buffer).wrapping_add(src.offset).wrapping_sub(*wlo);
            fills.push(msaaimg::Fill::guest(*layer, layer0, *wlo, *whi));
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

/// Whether a cell of a multisampled image is one this refill can serve: level 0 (Vulkan VUID-VkImageCreateInfo-samples-02257: an image of more than one
/// sample has `mipLevels` 1, so no other level is reachable; the named refusal stays as the proof) and a window inside the layer. Pure.
pub(in crate::gpu::native_frame::images) fn msaa_window(c: &Cell, slice_size: u64) -> Result<(), &'static str> {
    if c.level != 0 || c.window.0 >= c.window.1 || c.window.1 > slice_size {
        return Err(name::IMAGE_MEMORY_WRITE_NOT_APPLIED);
    }
    Ok(())
}

/// Where the window `[lo, hi)` of a layer of a multisampled surface lies on the device: its arena range is resident, mapped in one buffer, and the layer's
/// byte 0 is 4-byte aligned there (`device_layer`'s rule: the kernel loads dwords), and the words of each fragment plane exist (`MsaaLayout::plane_words`).
fn msaa_device_source(arena: &dyn Arena, ms: &detile::MsaaLayout, range: GuestRange, layer: u32, window: (u64, u64)) -> Result<BufRef, &'static str> {
    if arena.non_resident(range) {
        return Err(name::IMAGE_GPU_WRITTEN_NONRESIDENT);
    }
    let src = arena.locate(range).map_err(|_| name::IMAGE_GPU_WRITTEN_RANGE)?;
    let words_exist = (0..ms.frags).all(|s| ms.plane_words(s, layer, window.0, window.1).is_some());
    if words_exist && src.offset.wrapping_sub(window.0) % 4 == 0 {
        Ok(src)
    } else {
        Err(name::IMAGE_GPU_WRITTEN_RANGE)
    }
}
